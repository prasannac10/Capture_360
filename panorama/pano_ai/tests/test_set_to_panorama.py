import json
from pathlib import Path
import tempfile
import unittest
from argparse import Namespace

import numpy as np
import torch
from PIL import Image

from panorama.pano_ai.data.photo_set import PhotoSetDataset
from panorama.pano_ai.models.set_to_panorama import SetToPanorama
from panorama.pano_ai.train.train_photo_set import infer, train


def make_scene(root, name, source_scene_id=None, image_count=4):
    folder = Path(root) / name
    image_dir = folder / 'images'
    image_dir.mkdir(parents=True)
    for index in range(image_count):
        pixels = np.full((48, 64, 3), index * 20, dtype=np.uint8)
        Image.fromarray(pixels).save(image_dir / f'{index}.jpg')
    panorama = np.zeros((64, 128, 3), dtype=np.uint8)
    Image.fromarray(panorama).save(folder / 'panorama.png')
    if source_scene_id:
        (folder / 'scene.json').write_text(json.dumps({'source_scene_id': source_scene_id}))
    return folder


class SetToPanoramaTests(unittest.TestCase):
    def test_model_is_invariant_to_photo_order_and_supports_variable_set_size(self):
        torch.manual_seed(1)
        model = SetToPanorama(channels=8, output_size=(64, 128)).eval()
        images = torch.rand(1, 4, 3, 64, 64)
        with torch.no_grad():
            original = model(images)
            shuffled = model(images[:, [2, 0, 3, 1]])
            padded = torch.cat((images, torch.rand(1, 1, 3, 64, 64)), dim=1)
            masked = model(padded, torch.tensor([[True, True, True, True, False]]))
        self.assertEqual(tuple(original.shape), (1, 3, 64, 128))
        torch.testing.assert_close(original, shuffled, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(original, masked, atol=1e-6, rtol=1e-6)

    def test_dataset_reads_unordered_photos_and_checks_scene_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = make_scene(tmp, 'scene_a', image_count=4)
            dataset = PhotoSetDataset(tmp, image_size=64, output_size=(64, 128),
                                      min_images=4, max_images=8, random_order=True)
            sample = dataset[0]
            self.assertEqual(tuple(sample['images'].shape), (4, 3, 64, 64))
            self.assertEqual(tuple(sample['target'].shape), (3, 64, 128))
            self.assertEqual(sample['scene_id'], 'scene_a')
            Image.new('RGB', (64, 64)).save(folder / 'panorama.png')
            with self.assertRaisesRegex(ValueError, 'full-sphere 2:1'):
                PhotoSetDataset(tmp, image_size=64, output_size=(64, 128),
                                min_images=4, max_images=8)

    def test_source_scene_identity_is_available_for_split_leakage_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_scene(tmp, 'scene_a', source_scene_id='physical_place_1')
            dataset = PhotoSetDataset(tmp, image_size=64, output_size=(64, 128))
            self.assertEqual(dataset.source_scene_ids, {'physical_place_1'})

    def test_train_checkpoint_and_raw_photo_inference_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_scene(root / 'train', 'scene_train')
            make_scene(root / 'val', 'scene_val')
            output_dir = root / 'checkpoints'
            checkpoint = train(Namespace(
                train=str(root / 'train'), val=str(root / 'val'), out=str(output_dir),
                epochs=1, image_size=64, output_height=64, min_images=4,
                max_images=4, channels=8, lr=1e-4,
            ))
            output = root / 'prediction.png'
            infer(Namespace(
                checkpoint=str(checkpoint), output=str(output),
                images=[str(root / 'val' / 'scene_val' / 'images' / '*.jpg')],
            ))
            self.assertTrue(output.is_file())
            with Image.open(output) as image:
                self.assertEqual(image.size, (128, 64))


if __name__ == '__main__':
    unittest.main()
