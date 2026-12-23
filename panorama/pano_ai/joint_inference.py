"""Load one joint checkpoint and export a 12K panorama from original photos."""

import json
import os
from pathlib import Path
import tempfile

from PIL import Image
import torch

from panorama.stitching.capture import CameraFrame, Capture, CV_BASIS
from .alignment_check import check_overlaps
from .data.joint_photos import load_photos
from .models.joint_panorama import JointPanorama


@torch.inference_mode()
def stitch_photos(paths, checkpoint, output, tile=384):
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(
            f'Joint panorama checkpoint missing: {checkpoint}. Train the joint panorama model first.'
        )
    if tile < 1:
        raise ValueError('Output tile size must be positive')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    contract = state.get('contract')
    if contract not in (JointPanorama.contract, JointPanorama.preview_only_contract):
        raise ValueError(
            f'Expected a {JointPanorama.contract} checkpoint trained with the joint trainer'
        )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = JointPanorama(state['dim'], state['preview_edge']).to(device).eval()
    model.load_state_dict(state['model'], strict=True)
    photos = load_photos(
        paths, state['preview_edge'], device, native_refinement=contract == model.contract
    )
    cameras = model.encode(photos)
    rotation, intrinsics, gains = cameras
    frames = []
    for i, path in enumerate(photos['frame_paths']):
        rot = CV_BASIS @ rotation[i].cpu().numpy() @ CV_BASIS
        width, height = map(int, photos['image_size'][i].tolist())
        frames.append(
            CameraFrame(
                f'{i}-{path.name}',
                str(path),
                width,
                height,
                intrinsics[i].tolist(),
                rot.tolist(),
                [0.0, 0.0, 0.0],
                translation_known=False,
            )
        )
    capture = Capture(photos['frame_paths'][0].parent, frames, 'joint_exif_upright').validate()
    original_dir = capture.root
    name = original_dir.parent.name if original_dir.name == 'images' else original_dir.name
    destination = Path(output) / name
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / 'final_panorama.png'
    if path.resolve() in photos['frame_paths']:
        raise ValueError('Output would overwrite an input photo')
    pixels = model.render_image(photos, cameras, tile).numpy()
    h, w = pixels.shape[:2]
    report = check_overlaps(capture, w, 1.0, strict=False)
    # Alpha is source coverage, including valid black source pixels.
    report.update(
        contract=contract,
        output_resolution=[w, h],
        frames=len(frames),
        reference_photo=str(photos['frame_paths'][0]),
        max_p90_equatorial_px=1.0,
        cameras=[
            dict(
                path=f.filename,
                rotation=f.rotation,
                intrinsics=f.intrinsics,
                linear_rgb_gain=gains[i].tolist(),
            )
            for i, f in enumerate(frames)
        ],
        equator_coverage_fraction=float(pixels[h // 2, :, 3].mean() / 255),
    )
    with tempfile.NamedTemporaryFile(dir=destination, suffix='.png', delete=False) as handle:
        temp = Path(handle.name)
    try:
        Image.fromarray(pixels).save(temp, compress_level=3)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    (destination / 'metadata.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return destination
