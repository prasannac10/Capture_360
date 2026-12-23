"""Memory-bounded panorama decoder with tiled high-resolution output."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PanoramaConv2d(nn.Conv2d):
    """Same parameters as Conv2d, with periodic longitude and clamped poles."""
    def forward(self, x):
        py, px = self.padding
        if px:
            x = F.pad(x, (px, px, 0, 0), mode='circular')
        if py:
            x = F.pad(x, (0, 0, py, py), mode='replicate')
        return F.conv2d(x, self.weight, self.bias, self.stride, 0, self.dilation, self.groups)


class ResidualBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            PanoramaConv2d(c, c, 3, padding=1), nn.GELU(), PanoramaConv2d(c, c, 3, padding=1)
        )

    def forward(self, x):
        return F.gelu(x + self.net(x))


class LearnedViewFusion(nn.Module):
    """Learn per-pixel camera weights from native texture, footprint and scene features."""
    def __init__(self, dim):
        super().__init__()
        self.context = nn.Conv2d(dim, 4, 1)
        self.score = nn.Sequential(nn.Conv2d(8, 8, 3, padding=1), nn.GELU(), nn.Conv2d(8, 1, 1))

    def forward(self, features, source, region, size, gains):
        context = self.context(features)
        total = features.new_zeros((1, 1, *region[2:]), dtype=torch.float32)
        summed = total.new_zeros(1, 3, *region[2:])
        squared = torch.zeros_like(summed)
        for index, rgb, footprint in source.views(region, size, features.device):
            valid = footprint > 0
            # Global channel gains are shared by every tile of the same photo.
            linear = torch.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055).pow(2.4))
            linear = linear * gains[index].reshape(1, 3, 1, 1)
            color = torch.where(linear <= .0031308, linear * 12.92,
                                1.055 * linear.clamp_min(.0031308).pow(1 / 2.4) - .055)
            evidence = torch.cat((color * valid, footprint, context), 1)
            score = self.score(evidence).float()
            weight = (8 * torch.tanh(score)).exp() * valid
            summed = summed + weight * color
            squared = squared + weight * color.square()
            total = total + weight
        covered = total > 0
        source.record_coverage(region, size, covered)
        denom = total.clamp_min(1e-12)
        rgb = summed / denom
        variance = (squared / denom - rgb.square()).mean(1, keepdim=True).clamp_min(0)
        # Finite gradients when there is only one source.
        disagreement = (variance + 1e-8).sqrt() - 1e-4
        return rgb, covered.float(), disagreement


class MultiScalePanoramaDecoder(nn.Module):
    def __init__(
        self,
        dim=64,
        output_channels=3,
        output_size=(6000, 12000),
        refinement_blocks=3,
        output_tile=1024,
        output_overlap=64,
        detail_mode='features',
        residual_scale=0.1,
    ):
        super().__init__()
        if output_tile <= 0 or not 0 <= output_overlap < output_tile:
            raise ValueError('Require output_tile > output_overlap >= 0')
        self.output_size = output_size
        self.output_tile = output_tile
        self.output_overlap = output_overlap
        if detail_mode not in ('features', 'rgb_residual', 'learned_fusion'):
            raise ValueError('Unknown panorama detail mode')
        if not 0 < residual_scale <= 1:
            raise ValueError('residual_scale must be in (0, 1]')
        self.detail_mode, self.residual_scale = detail_mode, residual_scale
        self.view_fusion = LearnedViewFusion(dim) if detail_mode == 'learned_fusion' else None
        self.in_proj = nn.Sequential(PanoramaConv2d(dim, dim, 3, padding=1), nn.GELU())
        self.refine = nn.Sequential(
            *[ResidualBlock(dim) for _ in range(refinement_blocks)]
        )
        self.detail = nn.Sequential(
            nn.Conv2d(dim + (5 if detail_mode != 'features' else 0), dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim, output_channels, 3, padding=1),
        )
        if detail_mode != 'features':
            # Start as an exact native RGB skip; learn corrections, not texture
            # reconstruction from an upsampled feature canvas.
            nn.init.zeros_(self.detail[-1].weight)
            nn.init.zeros_(self.detail[-1].bias)

    def forward(self, x, source_sampler=None, region=None, gains=None):
        return self.forward_tiled(x, self.output_size, source_sampler, region, gains)

    def forward_tiled(self, x, size, source_sampler=None, region=None, gains=None):
        if self.detail_mode != 'features' and source_sampler is None:
            raise ValueError(f'{self.detail_mode} requires native source RGB sampling')
        if self.view_fusion is not None and gains is None:
            raise ValueError('Learned view fusion requires per-camera gains from the scene encoder')
        x = self.refine(self.in_proj(x))
        oh, ow = size
        th = self.output_tile
        ov = self.output_overlap
        step = th - ov
        if oh <= 0 or ow <= 0:
            raise ValueError('Output dimensions must be positive')
        top, left, rh, rw = region if region is not None else (0, 0, oh, ow)
        if min(top, left) < 0 or min(rh, rw) <= 0 or top + rh > oh or left + rw > ow:
            raise ValueError('Output crop must lie inside the panorama')
        out = x.new_zeros(x.shape[0], self.detail[-1].out_channels, rh, rw, dtype=torch.float32)
        wt = x.new_zeros(x.shape[0], 1, rh, rw, dtype=torch.float32)
        # Global output coordinates ensure tiles sample exactly the same lattice.
        # The learned camera score needs one extra pixel of native context.
        halo = 3 if self.view_fusion is not None else 2
        padded = F.pad(x.float(), (1, 1, 0, 0), mode='circular')
        fh, fw = x.shape[-2:]
        for y in range(top, top + rh, step):
            for xx in range(left, left + rw, step):
                y1, x1 = min(top + rh, y + th), min(left + rw, xx + th)
                rows = torch.arange(y - halo, y1 + halo, device=x.device, dtype=torch.float32)
                columns = torch.arange(xx - halo, x1 + halo, device=x.device, dtype=torch.float32)
                iy = 2 * (rows + .5) / oh - 1
                ix = ((columns + .5) * fw / ow - .5).remainder(fw)
                ix = 2 * (ix + 1.5) / (fw + 2) - 1
                gy, gx = torch.meshgrid(iy, ix, indexing='ij')
                grid = torch.stack((gx, gy), -1).unsqueeze(0).expand(x.shape[0], -1, -1, -1)
                with torch.autocast(device_type=x.device.type, enabled=False):
                    high = F.grid_sample(padded, grid, align_corners=False, padding_mode='border').to(x.dtype)
                if self.detail_mode != 'features':
                    source_region = (y - halo, xx - halo, len(rows), len(columns))
                    if self.view_fusion is not None:
                        rgb, coverage, disagreement = self.view_fusion(high, source_sampler, source_region, size, gains)
                    else:
                        rgb, coverage, disagreement = source_sampler(source_region, size, x.device)
                    inputs = torch.cat((high, rgb.to(high.dtype), coverage.to(high.dtype),
                                        disagreement.to(high.dtype)), 1)
                    residual = self.residual_scale * torch.tanh(self.detail(inputs).float())
                    pred = (rgb + residual).clamp(0, 1) * coverage
                else:
                    pred = torch.sigmoid(self.detail(high))
                pred = pred[:, :, halo:-halo, halo:-halo]
                out[:, :, y - top:y1 - top, xx - left:x1 - left] += pred
                wt[:, :, y - top:y1 - top, xx - left:x1 - left] += 1
        return out / wt.clamp_min(1e-6)
