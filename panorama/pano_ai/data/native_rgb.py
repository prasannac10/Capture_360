"""Native RGB skip inputs for neural decoding; no classical stitcher is used."""
from collections import OrderedDict

import numpy as np
import cv2
import torch
from torch.nn import functional as F

from ..models.tile_spherical import project_camera_pixels, ypr_to_rot
from .exposure import frame_gain
from .source_image import read_rgb


class NativePhotoSource:
    """Project original RGB pixels and expose each contributing camera separately."""
    def __init__(self, sample, cache_frames=2, coverage_size=None):
        self.sample = sample
        self.cache_frames = max(1, cache_frames)
        self.cache = OrderedDict()
        self.coverage_map = torch.zeros(coverage_size, dtype=torch.bool) if coverage_size else None

    def _planes(self, array):
        return array

    def _image(self, index):
        if index not in self.cache:
            with read_rgb(self.sample['frame_paths'][index], upright=self.sample.get('upright', False)) as image:
                array = np.array(image, copy=True)
            w, h = self.sample['image_size'][index].int().tolist()
            if array.shape[:2] != (h, w):
                raise ValueError('Native RGB pixels must match camera calibration')
            self.cache[index] = torch.from_numpy(self._planes(array)).permute(2, 0, 1)
            while len(self.cache) > self.cache_frames:
                self.cache.popitem(last=False)
        self.cache.move_to_end(index)
        return self.cache[index]

    def _projections(self, region, size, device):
        poses = self.sample['poses'].to(device).float()
        if poses.ndim == 2:
            poses = ypr_to_rot(poses)
        sizes = self.sample['image_size'].to(device).float()
        cameras = self.sample['camera_params'].to(device).float()
        for i in range(len(sizes)):
            with torch.autocast(device_type=device.type, enabled=False):
                u, v, valid, confidence = project_camera_pixels(
                    sizes[None, i:i+1], cameras[None, i:i+1], poses[None, i:i+1], *size, region=region)
            if bool(valid.any()):
                yield i, u, v, valid, confidence[:, 0]

    def _apply_gain(self, source, index):
        return source

    def native_grid(self, i, u, v, valid, device, margin=0):
        uu, vv = u[valid], v[valid]
        w, h = self.sample['image_size'][i].int().tolist()
        x0, y0 = max(0, int(uu.min()) - 1 - margin), max(0, int(vv.min()) - 1 - margin)
        x1, y1 = min(w, int(uu.max()) + 3 + margin), min(h, int(vv.max()) + 3 + margin)
        source = self._image(i)[:, y0:y1, x0:x1].to(device).float()[None] / 255.
        gx = 2 * (u[:, 0] - x0 + .5) / (x1 - x0) - 1
        gy = 2 * (v[:, 0] - y0 + .5) / (y1 - y0) - 1
        return source, torch.stack((gx, gy), -1)

    def views(self, region, size, device):
        for i, u, v, valid, confidence in self._projections(region, size, device):
            with torch.autocast(device_type=device.type, enabled=False):
                source, grid = self.native_grid(i, u, v, valid, device)
                source = self._apply_gain(source, i)
                sampled = F.grid_sample(source, grid, align_corners=False, padding_mode='border')
            yield i, sampled, confidence

    @torch.no_grad()
    def training_masks(self, region, size, device):
        counts = torch.zeros((1, 1, *region[2:]), device=device)
        for _, _, _, valid, _ in self._projections(region, size, device):
            counts += valid
        return (counts > 0).float(), (counts > 1).float()

    def record_coverage(self, region, output_size, coverage):
        if self.coverage_map is not None:
            top, left, height, width = region
            oh, ow = output_size
            y0, x0 = max(0, top), max(0, left)
            y1, x1 = min(oh, top + height), min(ow, left + width)
            if y1 > y0 and x1 > x0:
                self.coverage_map[y0:y1, x0:x1] |= coverage[0, 0, y0-top:y1-top, x0-left:x1-left].cpu()


class NativeRGBSource(NativePhotoSource):
    """V7 source ownership and photometric feathering for existing checkpoints."""
    def __init__(self, sample, cache_frames=2, coverage_size=None, photometric_blending=True,
                 blend_consistent_detail=False):
        super().__init__(sample, cache_frames, coverage_size)
        self.photometric_blending = photometric_blending
        self.blend_consistent_detail = blend_consistent_detail
        self.last_diagnostics = None

    def _planes(self, array):
        h, w = array.shape[:2]
        scale = min(1., 256. / max(w, h))
        small = cv2.resize(array, (max(1, round(w * scale)), max(1, round(h * scale))),
                           interpolation=cv2.INTER_AREA) if scale < 1 else array
        low = cv2.GaussianBlur(small, (0, 0), sigmaX=max(1., min(small.shape[:2]) / 32.),
                               borderType=cv2.BORDER_REFLECT_101)
        if scale < 1:
            low = cv2.resize(low, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.concatenate((array, low), axis=2)

    def _apply_gain(self, source, index):
        gain = frame_gain(self.sample, index)
        if np.all(np.asarray(gain) == 1.):
            return source
        gains = source.new_tensor(gain).expand(3).repeat(2).view(1, 6, 1, 1)
        linear = torch.where(source <= .04045, source / 12.92, ((source + .055) / 1.055).pow(2.4))
        linear = (linear * gains).clamp(0, 1)
        return torch.where(linear <= .0031308, linear * 12.92, 1.055 * linear.pow(1 / 2.4) - .055)

    def training_masks(self, region, size, device):
        _, coverage, _ = self(region, size, device)
        return coverage, self.last_diagnostics['seam_mask']

    @torch.no_grad()
    def __call__(self, region, output_size, device):
        top, left, height, width = region
        best = torch.zeros(1, 1, height, width, device=device)
        rgb = torch.zeros(1, 3, height, width, device=device)
        owner = torch.full_like(best, -1, dtype=torch.long)
        total = torch.zeros_like(best)
        summed, squared = torch.zeros_like(rgb), torch.zeros_like(rgb)
        owner_low = torch.zeros_like(rgb)
        low_sum, chroma_sum, chroma_squared = (torch.zeros_like(rgb) for _ in range(3))
        if self.blend_consistent_detail:
            detail_energy = torch.zeros_like(best)
        with torch.autocast(device_type=device.type, enabled=False):
            for index, sampled, weight in self.views(region, output_size, device):
                color, low = sampled[:, :3], sampled[:, 3:]
                choose = weight > best
                rgb = torch.where(choose, color, rgb)
                owner = torch.where(choose, index, owner)
                owner_low = torch.where(choose, low, owner_low)
                best = torch.maximum(best, weight)
                total += weight
                summed += color * weight
                squared += color.square() * weight
                low_sum += low * weight
                if self.blend_consistent_detail:
                    detail_energy += (color - low).square().mean(1, keepdim=True) * weight
                chroma = low - low.mean(1, keepdim=True)
                chroma_sum += chroma * weight
                chroma_squared += chroma.square() * weight
            mean = summed / total.clamp_min(1e-12)
            disagreement = (squared / total.clamp_min(1e-12) - mean.square()).clamp_min(0).mean(1, keepdim=True).sqrt()
            chroma_mean = chroma_sum / total.clamp_min(1e-12)
            chroma_spread = (chroma_squared / total.clamp_min(1e-12) - chroma_mean.square()).clamp_min(0).mean(1, keepdim=True).sqrt()
            # Smoothly reject incompatible colours. Brightness differences alone
            # do not disable low-frequency feathering.
            blend = ((.08 - chroma_spread) / .04).clamp(0, 1)
            blend = blend.square() * (3 - 2 * blend)
            if not self.photometric_blending:
                blend = torch.zeros_like(blend)
            mean_low = low_sum / total.clamp_min(1e-12)
            correction = blend * (mean_low - owner_low)
            if self.blend_consistent_detail:
                # Feather small texture/noise differences. At misregistered
                # edges, retain one view's detail to avoid a second edge.
                mean_detail = mean - mean_low
                variance = detail_energy / total.clamp_min(1e-12) - mean_detail.square().mean(1, keepdim=True)
                spread = variance.clamp_min(0).sqrt()
                agreement = ((8 / 255. - spread) / (6 / 255.)).clamp(0, 1)
                agreement = agreement.square() * (3 - 2 * agreement)
                correction += blend * agreement * (mean_detail - (rgb - owner_low))
            rgb = (rgb + correction).clamp(0, 1)
        coverage = best > 0
        boundary = torch.zeros_like(coverage)
        horizontal = (owner[..., 1:] != owner[..., :-1]) & coverage[..., 1:] & coverage[..., :-1]
        vertical = (owner[..., 1:, :] != owner[..., :-1, :]) & coverage[..., 1:, :] & coverage[..., :-1, :]
        boundary[..., 1:] |= horizontal
        boundary[..., :-1] |= horizontal
        boundary[..., 1:, :] |= vertical
        boundary[..., :-1, :] |= vertical
        seam = F.max_pool2d(boundary.float(), 9, stride=1, padding=4) * coverage
        self.last_diagnostics = dict(owner=owner, seam_mask=seam, coverage=coverage.float())
        self.record_coverage(region, output_size, coverage)
        return rgb, coverage.float(), disagreement


def native_source(detail_mode, sample, *, coverage_size=None, harmonize=False):
    if detail_mode == 'learned_fusion':
        return NativePhotoSource(sample, coverage_size=coverage_size)
    if detail_mode == 'rgb_residual':
        return NativeRGBSource(sample, coverage_size=coverage_size, blend_consistent_detail=harmonize)
    return None
