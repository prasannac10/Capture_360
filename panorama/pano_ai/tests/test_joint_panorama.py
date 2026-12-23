import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from panorama.stitching.capture import CameraFrame, Capture, CV_BASIS
from panorama.stitching.dispatcher import stitch
from panorama.pano_ai.data.prepare_mobile import render
from panorama.pano_ai.data.joint_photos import (
    load_photos,
    load_scene,
    tensor_photos,
    upright_camera,
)
from panorama.pano_ai.models.joint_panorama import JointPanorama, OUTPUT_SIZE, PhotometricAlignment
from panorama.pano_ai.models.tile_spherical import ypr_to_rot
from panorama.pano_ai.train.train_joint import fit
from panorama.pano_ai.train.run_training import run


def fixture(folder, size=(96, 192), dimensions=((96, 64), (64, 96), (90, 60)), seed=34):
    folder.mkdir(parents=True)
    directory = folder / 'images'
    directory.mkdir()
    rng = np.random.default_rng(seed)
    target = rng.integers(0, 256, (*size, 3), np.uint8)
    Image.fromarray(target).save(folder / 'panorama.png')
    frames = []
    for i, (w, h) in enumerate(dimensions):
        rotation = ypr_to_rot(torch.tensor([[i * 15.0, 0.0, 0.0]])).numpy()[0]
        f = 0.55 * max(w, h)
        frame = CameraFrame(
            str(i),
            f'images/{i}.png',
            w,
            h,
            [f, f, (w - 1) / 2, (h - 1) / 2],
            (CV_BASIS @ rotation @ CV_BASIS).tolist(),
            [0, 0, 0],
        )
        frames.append(frame)
        Image.fromarray(render(target, frame)).save(directory / f'{i}.png')
    capture = Capture(folder, frames, 'fixture')
    capture.save(folder / 'capture.json')
    return capture


class JointTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_photometric_updates_reduce_known_rotation_error(self):
        y, x = np.indices((512, 1024))
        gray = (
            128
            + 36 * np.sin(x * 0.12)
            + 33 * np.cos(y * 0.07 + x * 0.02)
            + 18 * np.sin(x * 0.048 - y * 0.13)
        )
        target = np.repeat(gray.astype(np.uint8)[:, :, None], 3, axis=2)
        truth = ypr_to_rot(torch.tensor([[0.0, 0.0, 0.0], [18.0, 0.0, 0.0]]))
        initial = ypr_to_rot(torch.tensor([[0.0, 0.0, 0.0], [18.8, 0.0, 0.0]]))
        k = torch.tensor([[280.0, 280.0, 179.5, 119.5]] * 2)
        images = []
        for i, rotation in enumerate(truth.numpy()):
            frame = CameraFrame(
                str(i),
                str(i),
                360,
                240,
                k[i].tolist(),
                (CV_BASIS @ rotation @ CV_BASIS).tolist(),
                [0, 0, 0],
            )
            images.append(torch.from_numpy(render(target, frame)).permute(2, 0, 1))
        photos = tensor_photos(images, 160, 'cpu')
        with torch.no_grad():
            refined = PhotometricAlignment()(photos, initial, k)
        self.assertLess((refined - truth).norm().item(), 0.3 * (initial - truth).norm().item())

    def test_native_detail_refines_rotation_with_flat_previews(self):
        # Mixed orientations observe one continuous textured scene at different exposures.
        truth = ypr_to_rot(torch.tensor([[0.0, 0.0, 0.0], [16.0, 0.0, 0.0]]))
        initial = ypr_to_rot(torch.tensor([[0.0, 0.0, 0.0], [16.08, 0.0, 0.0]]))
        sizes = [(960, 448), (448, 960)]
        k = torch.tensor([[690.0, 690.0, (w - 1) / 2, (h - 1) / 2] for w, h in sizes])
        images = []
        for i, (w, h) in enumerate(sizes):
            y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
            ray = torch.stack(
                ((x - k[i, 2]) / k[i, 0], (y - k[i, 3]) / k[i, 1], torch.ones_like(x)), -1
            )
            world = ray @ truth[i].T
            u, v = (world[..., :2] / world[..., 2:]).unbind(-1)
            texture = 45 * (193 * u + 71 * v).sin() + 42 * (61 * u - 217 * v).cos()
            gray = (128 + (1 - 0.25 * i) * texture + 12 * i).round().byte()
            images.append(gray.expand(3, -1, -1))
        photos = tensor_photos(images, 64, 'cpu')
        for preview in photos['alignment']:
            preview.fill_(128)
        align = PhotometricAlignment()
        coarse = align(dict(photos, native_gray=[]), initial, k)
        torch.testing.assert_close(coarse, initial)
        refined = align(photos, initial, k)
        torch.testing.assert_close(refined[0], truth[0])
        error = (refined[1] - truth[1]).norm()
        self.assertLess(error.item(), 0.8 * (coarse[1] - truth[1]).norm().item())
        error.backward()
        self.assertGreater(align.step.grad[1].abs().item(), 0)

        for original in photos['native_gray']:
            original.fill_(128)
        torch.testing.assert_close(align(photos, initial, k), coarse)

    def test_train_one_checkpoint_and_infer(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root / 'train' / 'first')
            val = root / 'val' / 'second'
            fixture(val)
            path = fit(
                root / 'train',
                root / 'val',
                root / 'weights',
                epochs=1,
                dim=16,
                preview_edge=64,
                crop=32,
                crops=1,
                size=(96, 192),
            )
            state = torch.load(path, weights_only=True)
            torch.manual_seed(42)
            initial = JointPanorama(16).state_dict()
            for key in (
                'camera.features.0.weight',
                'camera.descriptor.weight',
                'camera.readout.3.weight',
                'alignment.step',
                'seam.0.weight',
                'seam.2.weight',
                'finish.2.weight',
            ):
                self.assertGreater((initial[key] - state['model'][key]).abs().max().item(), 0, key)
            with patch('panorama.pano_ai.models.joint_panorama.OUTPUT_SIZE', (96, 192)):
                out = stitch([val / 'images'], root / 'out', engine='ai', checkpoint=path)
                session = stitch(val, root / 'session', engine='ai', checkpoint=path)
                self.assertEqual(
                    (out / 'final_panorama.png').read_bytes(),
                    (session / 'final_panorama.png').read_bytes(),
                )
            with Image.open(out / 'final_panorama.png') as im:
                self.assertEqual(im.size, (192, 96))
                self.assertGreater(np.asarray(im)[:, :, 3].max(), 0)
            report = json.loads((out / 'metadata.json').read_text())
            self.assertEqual(report['frames'], 3)
            self.assertEqual(report['contract'], JointPanorama.contract)
            self.assertEqual(OUTPUT_SIZE, (6000, 12000))

    def test_segmented_training_resumes_exactly_across_groups_and_epochs(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp, patch(
            'torch.cuda.is_available', return_value=False
        ):
            root = Path(temp)
            train, val = root / 'data/panorama/train', root / 'data/panorama/val'
            for seed, name in enumerate(('a', 'b', 'c')):
                fixture(train / name, seed=seed)
            fixture(val / 'held_out')
            options = dict(epochs=2, dim=16, preview_edge=64, crop=32, crops=1, size=(96, 192))
            baseline = fit(train, val, root / 'continuous', **options)
            output = root / 'sessions/joint_panorama'
            config = root / 'job.json'
            config.write_text(
                json.dumps(
                    dict(
                        dataset_root=str(root / 'data'),
                        output_dir=str(output.parent),
                        pipeline_config=str(
                            Path(__file__).resolve().parents[2] / 'stitching/config.yaml'
                        ),
                        cpu_threads=1,
                        epochs=2,
                        joint_panorama={
                            k: options[k] for k in ('dim', 'preview_edge', 'crop', 'crops')
                        },
                    )
                )
            )
            # Exercise the CLI's partial-session reporting using the small fixture output.
            with patch(
                'panorama.pano_ai.train.train_joint.fit',
                side_effect=lambda *a, **kw: fit(*a, **kw, size=options['size']),
            ), patch('panorama.pano_ai.train.train_joint.load_scene', wraps=load_scene) as opened:
                report = run(config, scenes_per_session=2)['tasks']['joint_panorama']
                self.assertEqual(opened.call_count, 2)
            self.assertEqual(
                (report['status'], report['scenes_done_in_epoch']), ('session_saved', 2)
            )
            self.assertFalse((output / 'joint_panorama_best.pt').exists())
            latest = Path(report['checkpoint'])
            state = torch.load(latest, weights_only=True)
            self.assertTrue(state['optimizer']['state'])
            self.assertEqual((state['next_epoch'], state['next_scene']), (1, 2))
            with self.assertRaisesRegex(ValueError, 'same joint settings'):
                fit(train, val, output, **dict(options, seed=99), scenes_per_session=2)

            def disconnect_on_validation(entry, size):
                if entry[0].parent == val:
                    raise OSError('share unavailable')
                return load_scene(entry, size)

            with patch(
                'panorama.pano_ai.train.train_joint.load_scene',
                side_effect=disconnect_on_validation,
            ):
                with self.assertRaisesRegex(OSError, 'share unavailable'):
                    fit(train, val, output, **options, scenes_per_session=2)
            self.assertEqual(torch.load(latest, weights_only=True)['next_scene'], 3)
            self.assertEqual(fit(train, val, output, **options, scenes_per_session=2), latest)
            self.assertEqual(fit(train, val, output, **options, scenes_per_session=2), latest)
            best = fit(train, val, output, **options, scenes_per_session=2)
            self.assertEqual(best.name, 'joint_panorama_best.pt')
            self.assertEqual(fit(train, val, output, **options, scenes_per_session=2), best)
            self.assertEqual(
                (output / 'training_log.jsonl').read_text(),
                (baseline.parent / 'training_log.jsonl').read_text(),
            )
            expected = torch.load(baseline, weights_only=True)
            for key, value in torch.load(best, weights_only=True)['model'].items():
                torch.testing.assert_close(value, expected['model'][key], atol=0, rtol=0)

    def test_native_tiles_and_longitude_wrap(self):
        with tempfile.TemporaryDirectory() as temp:
            capture = fixture(Path(temp) / 'scene')
            photos = load_photos([capture.image_path(f) for f in capture.frames], 64, 'cpu')
            model = JointPanorama(16).eval()
            rotations, intrinsics = zip(*(upright_camera(capture, f) for f in capture.frames))
            r = torch.tensor(np.stack(rotations), dtype=torch.float32)
            # Place the overlapping fixture across the equirectangular wrap.
            r = ypr_to_rot(torch.tensor([[180.0, 0.0, 0.0]])) @ r
            gains = torch.ones(3, 3)
            source = model.source(photos, (r, torch.tensor(intrinsics), gains))
            with torch.no_grad():
                model.finish[-1].weight.normal_(0, 0.05)
                model.seam[-1].weight[1:].normal_(0, 0.05)
                full, mask = model.render(source, gains, (0, 0, 96, 192), (96, 192))
                part, valid = model.render(source, gains, (34, 180, 28, 32), (96, 192))
            expected = torch.cat((full[:, :, :, 180:], full[:, :, :, :20]), -1)[:, :, 34:62]
            torch.testing.assert_close(part, expected, atol=2e-5, rtol=2e-5)
            self.assertTrue(valid.any())
            self.assertTrue(mask[..., 0].any())
            self.assertFalse(mask[..., 96].any())

    def test_direct_model_accepts_mixed_size_tensor_photos(self):
        model = JointPanorama(16, preview_edge=64).eval()
        photos = [
            torch.randint(256, (3, 90, 40), dtype=torch.uint8),
            torch.randint(256, (3, 40, 90), dtype=torch.uint8),
        ]
        with torch.inference_mode(), patch(
            'panorama.pano_ai.models.joint_panorama.OUTPUT_SIZE', (64, 128)
        ):
            image = model(photos)
        self.assertEqual(image.shape, (64, 128, 4))
        self.assertEqual(image.dtype, torch.uint8)
        self.assertTrue((image[:, :, 3] == 255).any())

    def test_photo_only_training_without_calibration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split in ('train', 'val'):
                capture = fixture(root / split / split)
                (capture.root / 'capture.json').unlink()
            path = fit(
                root / 'train',
                root / 'val',
                root / 'weights',
                epochs=1,
                dim=16,
                preview_edge=64,
                crop=32,
                crops=1,
                size=(96, 192),
            )
            self.assertTrue(path.is_file())
