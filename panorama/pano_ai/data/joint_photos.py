"""Original photos and optional camera supervision for joint panorama training."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from panorama.stitching.capture import CV_BASIS, expand_photo_paths, load_capture
from .source_image import read_rgb
from ..models.tile_spherical import ypr_to_rot


def rgb_tensor(image):
    return torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float().div_(255)


def _previews(image, edge, include_native=True):
    gray = image.convert('L')
    native = torch.from_numpy(np.array(gray, copy=True)) if include_native else None
    gray.thumbnail((768, 768), Image.Resampling.LANCZOS)
    image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    return rgb_tensor(image), torch.from_numpy(np.array(gray, copy=True))[None], native


def load_photos(paths, preview_edge, device, *, native_refinement=True):
    paths = [Path(p).resolve() for p in paths]
    if len(paths) < 2 or len(set(paths)) != len(paths):
        raise ValueError('Provide at least two distinct overlapping photos')
    if preview_edge < 32:
        raise ValueError('Preview long edge must be at least 32')
    previews, alignment, sizes, native_gray = [], [], [], []
    for path in paths:
        with read_rgb(path, upright=True) as image:
            sizes.append(image.size)
            preview, gray, native = _previews(image, preview_edge, native_refinement)
            if native is not None:
                native_gray.append(native)
            alignment.append(gray)
            previews.append(preview)
    return dict(
        frame_paths=paths,
        previews=previews,
        alignment=alignment,
        native_gray=native_gray,
        upright=True,
        image_size=torch.tensor(sizes, dtype=torch.float32, device=device),
    )


def tensor_photos(images, preview_edge, device):
    """Prepare a sequence of already-upright CHW uint8 images without padding originals."""
    if len(images) < 2:
        raise ValueError('Provide at least two overlapping photos')
    previews, alignment, originals, sizes, native_gray = [], [], [], [], []
    for image in images:
        if (
            image.dtype != torch.uint8
            or image.ndim != 3
            or image.size(0) != 3
            or min(image.shape[1:]) < 1
        ):
            raise ValueError('Tensor inputs must be upright CHW uint8 RGB photos')
        original = image.detach().cpu()
        with Image.fromarray(original.permute(1, 2, 0).numpy()) as im:
            sizes.append(im.size)
            preview, gray, native = _previews(im, preview_edge)
        native_gray.append(native)
        originals.append(original)
        previews.append(preview)
        alignment.append(gray)
    return dict(
        native_images=originals,
        previews=previews,
        alignment=alignment,
        native_gray=native_gray,
        image_size=torch.tensor(sizes, dtype=torch.float32, device=device),
    )


def upright_camera(capture, frame):
    with Image.open(capture.image_path(frame)) as image:
        tag = image.getexif().get(274, 1)
        if image.size != (frame.width, frame.height) or frame.projection != 'pinhole':
            raise ValueError(
                f'{frame.name}: training calibration must describe the original pinhole pixels'
            )
    rotation = CV_BASIS @ np.asarray(frame.rotation) @ CV_BASIS
    fx, fy, cx, cy = frame.intrinsics
    w, h = frame.width, frame.height
    if tag == 1:
        return rotation, (fx, fy, cx, cy)
    if tag == 3:
        return rotation @ np.diag([-1, -1, 1]), (fx, fy, w - 1 - cx, h - 1 - cy)
    clockwise = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    if tag == 6:
        return rotation @ clockwise.T, (fy, fx, h - 1 - cy, cx)
    if tag == 8:
        return rotation @ clockwise, (fy, fx, cy, w - 1 - cx)
    raise ValueError(
        f'{frame.name}: normalize mirrored pixels and calibration together before training'
    )


def scene_index(root):
    """Index scene identities without opening source photos on a network share."""
    result = []
    for folder in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        meta_path = folder / 'scene.json'
        meta = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.exists() else {}
        group = meta.get('source_scene_id', meta.get('scene_id', folder.name))
        result.append((folder, meta.get('reference_photo'), group))
    if not result:
        raise ValueError(f'No training scenes in {root}')
    return result


def load_scene(entry, size):
    folder, ref, group = entry
    target = next(
        (
            folder / name
            for name in (
                'final_panorama.png',
                'Edited.jpg',
                'panorama.png',
                'Stitched.jpg',
                'panorama.jpg',
                'final_panorama.jpg',
            )
            if (folder / name).is_file()
        ),
        None,
    )
    if target is None:
        raise ValueError(f'{folder}: missing final panorama training target')
    with Image.open(target) as im:
        if im.size != size[::-1] or im.getexif().get(274, 1) != 1:
            raise ValueError(
                f'{target}: expected an upright, native {size[1]} x {size[0]} target'
            )
    calibrated = any(
        (folder / item).is_file()
        for item in ('capture.json', 'ar_poses.jsonl', 'images/ar_poses.jsonl', 'poses.pt')
    )
    labels = None
    if calibrated:
        capture = load_capture(folder)
        paths = [capture.image_path(f) for f in capture.frames]
        poses, intrinsics = zip(*(upright_camera(capture, f) for f in capture.frames))
        labels = (
            torch.tensor(np.stack(poses), dtype=torch.float32),
            torch.tensor(intrinsics, dtype=torch.float32),
        )
    else:
        paths = expand_photo_paths([folder / 'images'])
    if ref:
        idx = [p.name for p in paths].index(ref)
        order = [idx] + [i for i in range(len(paths)) if i != idx]
        paths = [paths[i] for i in order]
        if labels is not None:
            labels = tuple(t[order] for t in labels)
    return paths, target, labels, group


def scenes(root, size):
    return [load_scene(entry, size) for entry in scene_index(root)]


def synthetic_cameras(panorama, rng, edge, device):
    """Draw overlapping training views and exact relative rotations from the same target."""
    n = int(rng.integers(4, 10))
    yaw = rng.uniform(-180, 180) + np.arange(n) * rng.uniform(16, 45)
    pitch = rng.uniform(-50, 50) + rng.uniform(-20, 20, n)
    angles = np.column_stack((yaw, pitch, rng.uniform(-30, 30, n)))
    rotations = ypr_to_rot(torch.tensor(angles, dtype=torch.float32))
    w_pano, h_pano = panorama.size
    pixels = np.asarray(panorama)
    views, sizes, intrinsics = [], [], []
    for rot in rotations.numpy():
        short = max(16, round(edge * rng.uniform(0.44, 0.8)))
        w, h = (short, edge) if rng.random() < 0.5 else (edge, short)
        f = edge * rng.uniform(0.55, 1.2)
        cx, cy = (w - 1) / 2, (h - 1) / 2
        y, x = np.indices((h, w), dtype=np.float32)
        rays = np.stack(((x - cx) / f, (y - cy) / f, np.ones_like(x)), -1) @ rot.T
        lon = np.arctan2(rays[..., 0], rays[..., 2])
        lat = np.arctan2(-rays[..., 1], np.hypot(rays[..., 0], rays[..., 2]))
        u = ((lon / (2 * np.pi) + 0.5) * w_pano - 0.5).astype(np.float32)
        v = ((0.5 - lat / np.pi) * h_pano - 0.5).clip(0, h_pano - 1).astype(np.float32)
        view = cv2.remap(pixels, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        views.append(rgb_tensor(view))
        sizes.append((w, h))
        intrinsics.append((f, f, cx, cy))
    return (
        dict(previews=views, image_size=torch.tensor(sizes, dtype=torch.float32, device=device)),
        rotations.to(device),
        torch.tensor(intrinsics, dtype=torch.float32, device=device),
    )
