"""Raw photo-set and final-panorama dataset for end-to-end experiments."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

PHOTO_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp'}


def _read_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert('RGB')


def _letterbox(image, size):
    image = image.copy()
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new('RGB', (size, size), (0, 0, 0))
    canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    array = np.asarray(canvas, dtype=np.float32) / 255.
    return torch.from_numpy(array.copy()).permute(2, 0, 1)


class PhotoSetDataset(Dataset):
    """Expected layout: <root>/<scene>/images/* plus final panorama image."""

    def __init__(self, root, image_size=256, output_size=(256, 512),
                 min_images=4, max_images=64, random_order=False):
        self.root = Path(root).resolve()
        self.image_size = int(image_size)
        self.output_size = tuple(output_size)
        self.min_images, self.max_images = int(min_images), int(max_images)
        self.random_order = random_order
        if self.image_size < 32 or len(self.output_size) != 2 or min(self.output_size) < 32:
            raise ValueError('Image and panorama dimensions must be at least 32')
        if self.output_size[1] != 2 * self.output_size[0]:
            raise ValueError('output_size must describe a 2:1 equirectangular panorama')
        if self.min_images < 1 or self.max_images < self.min_images:
            raise ValueError('Require 1 <= min_images <= max_images')
        if not self.root.is_dir():
            raise FileNotFoundError(self.root)
        self.scenes = []
        self.scene_ids, self.source_scene_ids = set(), set()
        for folder in sorted(path for path in self.root.iterdir() if path.is_dir()):
            image_dir = folder / 'images'
            photos = sorted(path for path in image_dir.iterdir()
                            if path.is_file() and path.suffix.lower() in PHOTO_EXTENSIONS) if image_dir.is_dir() else []
            panorama = next((folder / name for name in ('panorama.png', 'final_panorama.png',
                                                         'panorama.jpg', 'final_panorama.jpg')
                             if (folder / name).is_file()), None)
            if not photos and panorama is None:
                continue
            if not photos or panorama is None:
                raise ValueError(f'{folder}: require images/* and a final panorama image')
            if not self.min_images <= len(photos) <= self.max_images:
                raise ValueError(f'{folder}: expected {self.min_images}..{self.max_images} photos, got {len(photos)}')
            metadata_path = folder / 'scene.json'
            metadata = json.loads(metadata_path.read_text(encoding='utf-8')) if metadata_path.is_file() else {}
            scene_id = metadata.get('scene_id', folder.name)
            source_scene_id = metadata.get('source_scene_id', scene_id)
            if not isinstance(scene_id, str) or not scene_id or scene_id in self.scene_ids:
                raise ValueError(f'{folder}: scene_id must be unique and nonempty')
            if not isinstance(source_scene_id, str) or not source_scene_id:
                raise ValueError(f'{folder}: source_scene_id must be nonempty')
            target_image = _read_rgb(panorama)
            if target_image.width != 2 * target_image.height:
                raise ValueError(f'{panorama}: target must be a full-sphere 2:1 panorama')
            self.scenes.append((folder, photos, panorama, scene_id, source_scene_id))
            self.scene_ids.add(scene_id)
            self.source_scene_ids.add(source_scene_id)
        if not self.scenes:
            raise ValueError(f'No photo-set scenes found under {self.root}')

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, index):
        folder, photos, panorama, scene_id, source_scene_id = self.scenes[index]
        if self.random_order:
            order = torch.randperm(len(photos)).tolist()
            photos = [photos[i] for i in order]
        images = torch.stack([_letterbox(_read_rgb(path), self.image_size) for path in photos])
        target_image = _read_rgb(panorama).resize(
            (self.output_size[1], self.output_size[0]), Image.Resampling.LANCZOS
        )
        target = torch.from_numpy(np.asarray(target_image, dtype=np.float32).copy()).permute(2, 0, 1) / 255.
        return dict(images=images, target=target, scene_id=scene_id,
                    source_scene_id=source_scene_id, folder=str(folder))
