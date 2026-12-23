"""Train an experimental unordered raw-photo-set to panorama model."""

import argparse
import glob
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from ..data.photo_set import PHOTO_EXTENSIONS, PhotoSetDataset, _letterbox, _read_rgb
from ..models.set_to_panorama import SetToPanorama
from ..utils.checkpoint import save_atomic


def _loader(dataset, shuffle):
    return DataLoader(dataset, batch_size=1, shuffle=shuffle, num_workers=0)


def _loss(prediction, target):
    absolute = (prediction - target).abs().mean()
    pred_dx = prediction - torch.roll(prediction, shifts=1, dims=-1)
    target_dx = target - torch.roll(target, shifts=1, dims=-1)
    pred_dy = prediction[..., 1:, :] - prediction[..., :-1, :]
    target_dy = target[..., 1:, :] - target[..., :-1, :]
    return absolute + .2 * ((pred_dx - target_dx).abs().mean() +
                            (pred_dy - target_dy).abs().mean())


def train(args):
    if Path(args.train).resolve() == Path(args.val).resolve():
        raise ValueError('Training and validation must be separate scene directories')
    size = (args.output_height, args.output_height * 2)
    train_data = PhotoSetDataset(args.train, args.image_size, size, args.min_images,
                                 args.max_images, random_order=True)
    val_data = PhotoSetDataset(args.val, args.image_size, size, args.min_images, args.max_images)
    overlap = train_data.source_scene_ids & val_data.source_scene_ids
    if overlap:
        raise ValueError(f'Train/validation share physical scene IDs: {sorted(overlap)}')
    repeated_scenes = train_data.scene_ids & val_data.scene_ids
    if repeated_scenes:
        raise ValueError(f'Train/validation share scene IDs: {sorted(repeated_scenes)}')
    if args.epochs < 1 or args.channels < 8 or args.channels % 8 or args.lr <= 0:
        raise ValueError('epochs, channels (positive multiple of 8), and lr must be positive')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SetToPanorama(args.channels, size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    best = float('inf')
    history = []
    for epoch in range(args.epochs):
        row = {}
        for name, dataset, training in (
            ('train', train_data, True), ('val', val_data, False)
        ):
            model.train(training)
            losses = []
            with torch.set_grad_enabled(training):
                for batch in _loader(dataset, training):
                    images = batch['images'].to(device)
                    target = batch['target'].to(device)
                    if training:
                        images = images[:, torch.randperm(images.shape[1], device=device)]
                    prediction = model(images)
                    loss = _loss(prediction, target)
                    if not torch.isfinite(loss):
                        raise ValueError(f'Non-finite {name} loss at epoch {epoch + 1}')
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                        optimizer.step()
                    losses.append(float(loss.detach()))
            row[name] = sum(losses) / len(losses)
        history.append(dict(epoch=epoch + 1, **row))
        print(json.dumps(history[-1]), flush=True)
        if row['val'] < best:
            best = row['val']
            save_atomic(dict(
                contract=SetToPanorama.contract,
                model=model.state_dict(),
                channels=args.channels,
                image_size=args.image_size,
                output_size=size,
                min_images=args.min_images,
                max_images=args.max_images,
                epoch=epoch + 1,
                val_loss=best,
                train_scene_ids=sorted(train_data.scene_ids),
                validation_scene_ids=sorted(val_data.scene_ids),
                train_source_scene_ids=sorted(train_data.source_scene_ids),
                validation_source_scene_ids=sorted(val_data.source_scene_ids),
            ), out / 'photo_set_best.pt')
        (out / 'training_log.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    return out / 'photo_set_best.pt'


def infer(args):
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint.get('contract') != SetToPanorama.contract:
        raise ValueError('Checkpoint is not an unordered photo-set panorama model')
    paths = []
    for value in args.images:
        path = Path(value)
        matches = sorted(path.iterdir()) if path.is_dir() else (
            [Path(match) for match in sorted(glob.glob(value))] or ([path] if path.is_file() else [])
        )
        paths.extend(candidate for candidate in matches
                     if candidate.is_file() and candidate.suffix.lower() in PHOTO_EXTENSIONS)
    if not checkpoint['min_images'] <= len(paths) <= checkpoint['max_images']:
        raise ValueError(f"Checkpoint expects {checkpoint['min_images']}..{checkpoint['max_images']} photos")
    size = int(checkpoint['image_size'])
    images = []
    for path in paths:
        images.append(_letterbox(_read_rgb(path), size))
    model = SetToPanorama(checkpoint['channels'], tuple(checkpoint['output_size']))
    model.load_state_dict(checkpoint['model'], strict=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    with torch.no_grad():
        prediction = model(torch.stack(images).unsqueeze(0).to(device))[0]
    pixels = (prediction.cpu().permute(1, 2, 0).numpy().clip(0, 1) * 255).round().astype('uint8')
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(output)
    print(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    fit = sub.add_parser('train')
    fit.add_argument('--train', required=True)
    fit.add_argument('--val', required=True)
    fit.add_argument('--out', required=True)
    fit.add_argument('--epochs', type=int, default=50)
    fit.add_argument('--image-size', type=int, default=256)
    fit.add_argument('--output-height', type=int, default=256)
    fit.add_argument('--min-images', type=int, default=30)
    fit.add_argument('--max-images', type=int, default=40)
    fit.add_argument('--channels', type=int, default=32)
    fit.add_argument('--lr', type=float, default=1e-4)
    fit.set_defaults(function=train)
    predict = sub.add_parser('infer')
    predict.add_argument('--checkpoint', required=True)
    predict.add_argument('--output', required=True)
    predict.add_argument('images', nargs='+')
    predict.set_defaults(function=infer)
    args = parser.parse_args(argv)
    result = args.function(args)
    if args.command == 'train':
        print(result)


if __name__ == '__main__':
    main()
