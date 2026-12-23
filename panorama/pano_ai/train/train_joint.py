"""Train camera estimation, color and native seam fusion with one optimizer."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from filelock import FileLock
from PIL import Image
import torch
import torch.nn.functional as F

from ..data.joint_photos import load_photos, load_scene, rgb_tensor, scene_index, synthetic_cameras
from ..models.joint_panorama import JointPanorama, OUTPUT_SIZE, patch_rays
from ..utils.checkpoint import save_atomic


def camera_loss(encoding, rotation, intrinsics, sizes):
    predicted, (logits, same_view, points) = encoding
    poses, k, _ = predicted
    relative = rotation[:1].transpose(1, 2) @ rotation
    with torch.no_grad():
        rays = patch_rays(points, intrinsics, rotation).reshape(-1, 3)
        cosine = (rays @ rays.T).masked_fill(same_view, -2.0)
        nearest, match = cosine.max(1)
        # Supervise only nearby patch centres in overlapping training photos.
        visible = nearest > 0.996
    correspondence = logits.new_zeros(())
    if visible.any():
        correspondence = F.cross_entropy(
            logits.masked_fill(same_view, -1e4)[visible], match[visible]
        )
    return (
        (poses - relative).square().sum(dim=(1, 2)).mean()
        + F.smooth_l1_loss(k[:, :2].log(), intrinsics[:, :2].log())
        + F.smooth_l1_loss(k[:, 2:] / sizes, intrinsics[:, 2:] / sizes)
        + 0.1 * correspondence
    )


def view_reprojection(photos, rotations, intrinsics, reference):
    """Look up the target color for rays from each photo, including initially misplaced views."""
    ph, pw = reference.shape[-2:]
    # One wrapped column on each side supports bilinear sampling through the meridian.
    reference = F.pad(reference, (1, 1, 0, 0), mode='circular')
    axis = (torch.arange(32, device=reference.device) + 0.5) / 32
    y, x = torch.meshgrid(axis, axis, indexing='ij')
    points = torch.stack((x, y), -1)[None] * photos['image_size'][:, None, None] - 0.5
    rays = (points - intrinsics[:, None, None, 2:]) / intrinsics[:, None, None, :2]
    rays = torch.cat((rays, torch.ones_like(rays[..., :1])), -1)
    world = torch.einsum('nhwk,nik->nhwi', rays, rotations)
    lon = torch.atan2(world[..., 0], world[..., 2])
    lat = torch.atan2(-world[..., 1], world[..., ::2].norm(dim=-1).clamp_min(1e-7))
    grid = torch.stack((lon / torch.pi * pw / (pw + 2), -2 * lat / torch.pi), -1)
    predicted = F.grid_sample(
        reference.expand(len(grid), -1, -1, -1), grid, align_corners=False, padding_mode='border'
    )
    actual = torch.cat(
        [F.interpolate(img[None], size=(32, 32), mode='area') for img in photos['previews']]
    )
    actual = actual.to(reference.device)
    # Center per-view color to tolerate exposure and white-balance differences.
    return F.smooth_l1_loss(
        predicted - predicted.mean((2, 3), keepdim=True),
        actual - actual.mean((2, 3), keepdim=True),
        beta=0.05,
    )


def pixel_loss(rgb, target, covered, overlap):
    weight = covered.float() + overlap.float()

    def error(delta, mask):
        return (delta.abs() * mask).sum() / (3 * mask.sum()).clamp_min(1)

    diff = rgb - target
    return (
        error(diff, weight)
        + 0.25
        * error(diff[..., 1:] - diff[..., :-1], torch.minimum(weight[..., 1:], weight[..., :-1]))
        + 0.25
        * error(
            diff[:, :, 1:] - diff[:, :, :-1], torch.minimum(weight[:, :, 1:], weight[:, :, :-1])
        )
    )


def target_crop(target, top, left, length):
    w = target.width
    left %= w
    first = min(length, w - left)
    pieces = [rgb_tensor(target.crop((left, top, left + first, top + length)))]
    if first < length:
        pieces.append(rgb_tensor(target.crop((0, top, length - first, top + length))))
    return torch.cat(pieces, dim=-1)[None]


def scene_loss(model, scene, rng, device, edge, crop, crops, size):
    paths, target_path, labels, _ = scene
    if labels is not None and model.training:
        # The reference can change for calibrated training scenes because their
        # labels attach the training renderer to the correct panorama coordinates.
        order = rng.permutation(len(paths))
        paths = [paths[i] for i in order]
        labels = tuple(value[order.tolist()] for value in labels)
    photos = load_photos(paths, edge, device)
    encoding = model.encode(photos, return_matches=True)
    cameras, _ = encoding
    rotations, k, gains = cameras
    metrics = {}
    h, w = size
    with Image.open(target_path) as original:
        target = original.convert('RGB') if original.mode != 'RGB' else original
        overview = target.resize((min(1024, w), min(512, h)), Image.Resampling.LANCZOS)
        geometry = rotations.new_zeros(())
        if model.training:
            synth, sr, sk = synthetic_cameras(overview, rng, edge, device)
            geometry = camera_loss(
                model.encode(synth, return_matches=True), sr, sk, synth['image_size']
            )
        if labels is not None:
            truth, true_k = (value.to(device) for value in labels)
            geometry = geometry + camera_loss(encoding, truth, true_k, photos['image_size'])
            rotations = truth[:1] @ rotations
            with torch.no_grad():
                relative = rotations[1:].transpose(1, 2) @ truth[1:]
                cosine = (relative.diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2
                metrics['mean_rotation_error_deg'] = (
                    cosine.clamp(-1, 1).acos().rad2deg().mean().item()
                )
        ref = rgb_tensor(overview)[None].to(device)
        geometry = geometry + view_reprojection(photos, rotations, k, ref)
        source = model.source(photos, (rotations, k, gains))
        low = (min(96, h), min(96, h) * 2)
        rgb, valid, overlap = model.render(source, gains, (0, 0, *low), low, overlaps=True)
        ref = F.interpolate(ref, size=low, mode='area')
        appearance = pixel_loss(rgb, ref, valid, overlap)
        # Missing coverage counts in selection even if no source projects there.
        coverage_error = (rgb - ref).abs().mean()
        metrics['overview_coverage'] = valid.float().mean().item()
        metrics['overview_rgb_mae'] = coverage_error.detach().item()
        # Train the native appearance heads at correctly calibrated overlaps too,
        # so early pose errors cannot starve them of seam or color supervision.
        crop_source = source
        sampling_mask = overlap
        if labels is not None and model.training:
            crop_source = model.source(photos, (truth, true_k, gains))
            with torch.no_grad():
                _, gt_valid, sampling_mask = model.render(
                    crop_source, gains, (0, 0, *low), low, overlaps=True
                )
                if not sampling_mask.any():
                    sampling_mask = gt_valid
        if not sampling_mask.any():
            sampling_mask = valid
        candidates = sampling_mask[0, 0].nonzero().cpu().numpy()
        native = rgb.new_zeros(())
        seam_error, seam_pixels = 0.0, 0
        for _ in range(crops):
            if len(candidates):
                y, x = candidates[rng.integers(len(candidates))]
                top = int(np.clip((y + 0.5) * h / low[0] - crop / 2, 0, h - crop))
                left = int((x + 0.5) * w / low[1] - crop / 2) % w
            else:
                top, left = int(rng.integers(h - crop + 1)), int(rng.integers(w))
            label = target_crop(target, top, left, crop).to(device)
            rgb, valid, overlap = model.render(
                crop_source, gains, (top, left, crop, crop), size, overlaps=True
            )
            native = native + pixel_loss(rgb, label, valid, overlap)
            seam_error += ((rgb.detach() - label).abs() * overlap).sum().item()
            seam_pixels += 3 * overlap.sum().item()
        if seam_pixels:
            metrics['native_overlap_rgb_mae'] = seam_error / seam_pixels
    return geometry + appearance + native / crops + coverage_error, metrics


def fit(
    train_root,
    val_root,
    output,
    *,
    epochs=50,
    dim=96,
    preview_edge=320,
    crop=256,
    crops=3,
    lr=0.0002,
    seed=42,
    size=OUTPUT_SIZE,
    finetune=None,
    scenes_per_session=None,
):
    if epochs < 1 or crops < 1 or not 2 <= crop <= size[0] or lr <= 0 or preview_edge < 32:
        raise ValueError('Invalid joint training dimensions, epochs, crop count or learning rate')
    if scenes_per_session is not None and (
        type(scenes_per_session) is not int or scenes_per_session < 1
    ):
        raise ValueError('scenes_per_session must be a positive integer')
    train, val = scene_index(train_root), scene_index(val_root)
    if {s[2] for s in train} & {s[2] for s in val}:
        raise ValueError('Train and validation must contain different physical scenes')
    settings = dict(
        dim=dim,
        preview_edge=preview_edge,
        crop=crop,
        crops=crops,
        lr=lr,
        seed=seed,
        size=tuple(size),
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / 'joint_training.lock'), timeout=0):
        return _train(train, val, output, epochs, scenes_per_session, settings, finetune)


def _publish_epochs(output, best_checkpoint, history):
    """The atomic training checkpoint is authoritative if publication was interrupted."""
    save_atomic(best_checkpoint, output / 'joint_panorama_best.pt')
    (output / 'training_log.jsonl').write_text(
        ''.join(json.dumps(row) + '\n' for row in history), encoding='utf-8'
    )


def _train(train, val, output, epochs, scenes_per_session, settings, finetune):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seed = settings['seed']
    edge, size = settings['preview_edge'], settings['size']
    torch.manual_seed(seed)
    model = JointPanorama(settings['dim'], edge).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'])
    best_path = output / 'joint_panorama_best.pt'
    latest = output / 'joint_panorama_last.pt'
    segmented = scenes_per_session is not None or latest.exists()
    # Names, reference photos and physical scene groups identify each ordered split.
    manifest = [[(entry[0].name, *entry[1:]) for entry in split] for split in (train, val)]
    signature = hashlib.sha256(json.dumps(manifest).encode()).hexdigest()
    epoch, offset = 1, 0
    train_stats, history = {}, []
    best_loss, best_checkpoint = float('inf'), None
    numpy_state = None
    if latest.exists():
        saved = torch.load(latest, map_location='cpu', weights_only=True)
        if (
            saved['contract'] != model.contract
            or saved['settings'] != settings
            or saved['dataset_signature'] != signature
        ):
            raise ValueError('Resume requires the same joint settings, scene list and split')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        epoch, offset = saved['next_epoch'], saved['next_scene']
        numpy_state, train_stats = saved['numpy_state'], saved['train_stats']
        best_checkpoint, history = saved['best_checkpoint'], saved['history']
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'cuda' and saved['cuda_rng'] is not None:
            torch.cuda.set_rng_state(saved['cuda_rng'], device)
        del saved
        if best_checkpoint is not None:
            best_loss = best_checkpoint['val_loss']
            if offset == 0 or not best_path.exists():
                _publish_epochs(output, best_checkpoint, history)
        if epoch > epochs:
            return best_path
    else:
        if segmented and best_path.exists():
            raise ValueError(
                'This output already has best weights without session progress. '
                'Choose a new output_dir and use finetune to initialize from them.'
            )
        if finetune:
            state = torch.load(finetune, map_location='cpu', weights_only=True)
            if (
                state['contract'] not in (model.contract, model.preview_only_contract)
                or state['preview_edge'] != edge
                or state['dim'] != settings['dim']
            ):
                raise ValueError('Fine-tuning requires matching joint model settings')
            model.load_state_dict(state['model'], strict=True)

    @lru_cache(maxsize=None)
    def scene(entry):
        return load_scene(entry, size)

    def save_session(next_epoch, next_scene, rng_state, metrics):
        save_atomic(
            dict(
                contract=model.contract,
                dim=settings['dim'],
                preview_edge=edge,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                settings=settings,
                dataset_signature=signature,
                next_epoch=next_epoch,
                next_scene=next_scene,
                train_scene_count=len(train),
                train_stats=metrics,
                numpy_state=rng_state,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                history=history,
                best_checkpoint=best_checkpoint,
            ),
            latest,
        )

    def run_scene(entry, rng, stats):
        loss, metrics = scene_loss(
            model, scene(entry), rng, device, edge, settings['crop'], settings['crops'], size
        )
        if not torch.isfinite(loss):
            raise ValueError(f'Non-finite loss at {entry[0]}')
        if model.training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
        for key, value in dict(loss=loss.detach().item(), **metrics).items():
            stats.setdefault(key, []).append(value)

    for current in range(epoch, epochs + 1):
        rng = np.random.default_rng(seed + current)
        order = rng.permutation(len(train))
        if numpy_state is not None:
            rng.bit_generator.state = numpy_state
        end = min(len(train), offset + scenes_per_session) if scenes_per_session else len(train)
        model.train()
        with torch.enable_grad():
            for index in order[offset:end]:
                run_scene(train[index], rng, train_stats)
        if segmented and end > offset:
            # Also commit the final group before reading validation from the share.
            save_session(current, end, rng.bit_generator.state, train_stats)
        if end < len(train):
            print(f'Epoch {current}: saved {end}/{len(train)} training scenes.', flush=True)
            return latest

        model.eval()
        val_stats = {}
        with torch.no_grad():
            rng = np.random.default_rng(seed)
            for entry in val:
                run_scene(entry, rng, val_stats)
        row = dict(
            epoch=current,
            train_loss=float(np.mean(train_stats.pop('loss'))),
            val_loss=float(np.mean(val_stats.pop('loss'))),
            train_metrics={k: float(np.mean(v)) for k, v in train_stats.items()},
            validation_metrics={k: float(np.mean(v)) for k, v in val_stats.items()},
        )
        if row['val_loss'] < best_loss:
            best_loss = row['val_loss']
            best_checkpoint = dict(
                contract=model.contract,
                dim=settings['dim'],
                preview_edge=edge,
                model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                **row,
            )
            if not segmented:
                save_atomic(best_checkpoint, best_path)
        if segmented:
            history.append(row)
            save_session(current + 1, 0, None, {})
            _publish_epochs(output, best_checkpoint, history)
        else:
            with (output / 'training_log.jsonl').open('a', encoding='utf-8') as log:
                log.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)
        if scenes_per_session and current < epochs:
            return latest
        offset, train_stats, numpy_state = 0, {}, None
    return best_path
