"""Photo-only camera estimation and native-resolution spherical fusion in one model."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..data.native_rgb import NativePhotoSource

OUTPUT_SIZE = (6000, 12000)  # height, width


def rotation_6d(value):
    a, b = value.chunk(2, dim=-1)
    x = F.normalize(a, dim=-1)
    y = F.normalize(b - (x * b).sum(-1, keepdim=True) * x, dim=-1)
    return torch.stack((x, y, torch.linalg.cross(x, y)), dim=-1)


def patch_rays(points, k, rotation):
    xy = (points - k[:, None, 2:]) / k[:, None, :2]
    rays = F.normalize(torch.cat((xy, torch.ones_like(xy[..., :1])), -1), dim=-1)
    return rays @ rotation.transpose(1, 2)


def rotation_update(delta):
    x, y, z = delta.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(-1, 3, 3)
    return torch.matrix_exp(skew)


def refine_rotations(rotation, rays, similarity, same_view):
    # A mutual soft match contributes a bounded angular update. Unmatched
    # patches exert no force. Rotation remains in SO(3) after each update.
    flat = rays.reshape(-1, 3)
    angle_cosine = (flat @ flat.T).clamp(-1, 1)
    allowed = (~same_view) & (angle_cosine > 0.94)
    logits = (similarity + 40 * (angle_cosine - 1)).masked_fill(~allowed, -1e4)
    mutual = logits.softmax(1) * logits.softmax(0) * allowed
    support = mutual.sum(1, keepdim=True)
    torque = torch.linalg.cross(flat, mutual @ flat).reshape_as(rays).sum(1)
    delta = 0.5 * torque / support.reshape(*rays.shape[:2]).sum(1, keepdim=True).clamp_min(1.0)
    rotated = rotation_update(delta) @ rotation
    return rotated[:1].transpose(-1, -2) @ rotated


@torch.no_grad()
def neighbor_views(rotation):
    forward = rotation[:, :, 2]
    similarity = forward @ forward.T
    similarity.fill_diagonal_(-2)
    return similarity.topk(min(6, len(rotation) - 1), dim=1).indices


def rotation_jacobian(xy, gx, gy):
    x, y = xy.clamp(-8, 8).unbind(-1)
    return torch.stack(
        (gx * x * y + gy * (1 + y * y), -gx * (1 + x * x) - gy * x * y, gx * y - gy * x),
        -1,
    )


def native_samples(images, pixels):
    """Gather four CPU uint8 taps per point. Bilinear weights stay on the model device."""
    samples = []
    for image, points in zip(images, pixels):
        height, width = image.shape
        x = points[..., 0].clamp(0, width - 1)
        y = points[..., 1].clamp(0, height - 1)
        ix, iy = x.long(), y.long()
        right = (ix + 1).clamp_max(width - 1)
        below = (iy + 1).clamp_max(height - 1) * width
        row = iy * width
        indices = torch.stack((row + ix, row + right, below + ix, below + right), -1)
        taps = image.view(-1)[indices.cpu()].to(device=points.device, dtype=points.dtype) / 255
        a, b, c, d = taps.unbind(-1)
        u, v = x - ix, y - iy
        upper, lower = torch.lerp(a, b, u), torch.lerp(c, d, u)
        samples.append(
            torch.stack(
                (torch.lerp(upper, lower, v), torch.lerp(b - a, d - c, v), lower - upper), -1
            )
        )
    return torch.stack(samples).unbind(-1)


class PhotometricAlignment(nn.Module):
    """Estimate rotation corrections from two preview scales and native overlap patches."""

    def __init__(self):
        super().__init__()
        self.log_damping = nn.Parameter(torch.tensor([-5.0, -6.0]))
        self.step = nn.Parameter(torch.zeros(2))

    def _rotation_step(self, jac, residual, weight, level, max_angle, *, check_support=False):
        n = len(jac)
        jac = jac.reshape(n, -1, 3)
        weight = weight.reshape(n, -1)
        weighted = jac.transpose(1, 2) * weight[:, None]
        hessian = weighted @ jac
        damp = self.log_damping[level].clamp(-12, 2).exp() * weight.sum(1).clamp_min(1)
        eye = torch.eye(3, device=jac.device, dtype=jac.dtype)
        rhs = -(weighted @ residual.reshape(n, -1, 1))
        if check_support:
            with torch.no_grad():
                eigen = torch.linalg.eigvalsh(hessian.detach())
                supported = (eigen[:, 0] > 1e-5 * eigen[:, -1])[:, None, None]
            hessian = torch.where(supported, hessian, eye)
            rhs = torch.where(supported, rhs, 0)
        delta = torch.linalg.solve(hessian + (damp + 1e-4)[:, None, None] * eye, rhs).squeeze(-1)
        delta = delta / (delta.norm(dim=-1, keepdim=True) / max_angle).clamp_min(1)
        return delta * self.step[level].sigmoid()

    def _native_update(self, photos, rotation, k):
        images, sizes = photos['native_gray'], photos['image_size']
        # Uniformly distributed windows retain their 5x5 native pixel footprint in each view.
        axis = (torch.arange(8, device=k.device) + 0.5) / 8
        y, x = torch.meshgrid(axis, axis, indexing='ij')
        centers = (torch.stack((x, y), -1).reshape(1, 64, 2) * (sizes[:, None] - 1)).round()
        offsets = torch.arange(-2, 3, device=k.device)
        dy, dx = torch.meshgrid(offsets, offsets, indexing='ij')
        points = centers[:, :, None] + torch.stack((dx, dy), -1).reshape(1, 1, 25, 2)
        inside = ((points >= 0) & (points <= sizes[:, None, None] - 1)).all((-1, -2))
        ref, _, _ = native_samples(images, points)
        neighbors = neighbor_views(rotation)
        rays = patch_rays(points.flatten(1, 2), k, rotation).reshape(*points.shape[:-1], 3)
        local = torch.einsum('njpqk,nkl->njpql', rays[neighbors], rotation)
        xy = local[..., :2] / local[..., 2:].clamp_min(1e-4)
        pixels = xy * k[:, None, None, None, :2] + k[:, None, None, None, 2:]
        valid = (pixels >= 0) & (pixels < sizes[:, None, None, None] - 1)
        overlap = inside[neighbors] & valid.all((-1, -2)) & (local[..., 2] > 0).all(-1)
        signal, dx, dy = native_samples(images, pixels)
        target = signal - signal.mean(-1, keepdim=True)
        ref = ref[neighbors]
        ref = ref - ref.mean(-1, keepdim=True)
        # Fit a gain and offset per patch so exposure changes do not drive camera rotation.
        ref_power = ref.square().sum(-1, keepdim=True).clamp_min(1e-8)
        cross = (target * ref).sum(-1, keepdim=True)
        gain = cross / ref_power
        residual = target - gain * ref
        with torch.no_grad():
            power = target.square().sum(-1, keepdim=True)
            corr = cross / (ref_power * power).clamp_min(1e-12).sqrt()
            textured = (ref_power > 25 * 0.012**2) & (power > 25 * 0.012**2)
            good = overlap & (textured & (corr > 0.6)).squeeze(-1)
            good = good & (good.sum((1, 2)) >= 3)[:, None, None]
            weight = good[..., None] / (1 + (residual / 0.04).square())
        jac = rotation_jacobian(xy, dx * k[:, 0, None, None, None], dy * k[:, 1, None, None, None])
        jac = jac - jac.mean(-2, keepdim=True)
        jac = (
            jac
            - ref[..., None] * (ref[..., None] * jac).sum(-2, keepdim=True) / ref_power[..., None]
        )
        max_angle = 3 / k[:, :2].amax(-1, keepdim=True)
        delta = self._rotation_step(jac, residual, weight, 1, max_angle, check_support=True)
        # Keep the first photo's coordinate system fixed even if other views lack support.
        return torch.cat((rotation[:1], rotation[1:] @ rotation_update(delta[1:])))

    def forward(self, photos, rotation, k):
        sizes = photos['image_size']
        focal = 2 * k[:, :2] / sizes
        center = 2 * (k[:, 2:] + 0.5) / sizes - 1
        if 'alignment' in photos:
            gray = [im.to(sizes.device).float()[None] / 255 for im in photos['alignment']]
        else:
            gray = [im.to(sizes.device).mean(0)[None, None] for im in photos['previews']]
        n = len(gray)
        for level, (resolution, samples) in enumerate(((96, 16), (384, 32))):
            images = torch.cat(
                [
                    F.interpolate(
                        im,
                        (resolution, resolution),
                        mode='bilinear',
                        align_corners=False,
                        antialias=True,
                    )
                    for im in gray
                ]
            )
            padded = F.pad(images, (1, 1, 1, 1), mode='replicate')
            dx = (padded[:, :, 1:-1, 2:] - padded[:, :, 1:-1, :-2]) * (resolution / 4)
            dy = (padded[:, :, 2:, 1:-1] - padded[:, :, :-2, 1:-1]) * (resolution / 4)
            axis = (torch.arange(samples, device=sizes.device) + 0.5) * (2 / samples) - 1
            y, x = torch.meshgrid(axis, axis, indexing='ij')
            grid = torch.stack((x, y), -1).reshape(1, -1, 1, 2).expand(n, -1, -1, -1)
            ref = F.grid_sample(images, grid, align_corners=False)[:, 0, :, 0]
            xy = (grid[:, :, 0] - center[:, None]) / focal[:, None]
            rays = torch.cat((xy, torch.ones_like(xy[:, :, :1])), -1) @ rotation.transpose(1, 2)
            neighbors = neighbor_views(rotation)
            local = torch.einsum('njpk,nkl->njpl', rays[neighbors], rotation)
            xy = local[..., :2] / local[..., 2:].clamp_min(1e-4)
            grid = xy * focal[:, None, None] + center[:, None, None]
            valid = (local[..., 2] > 0) & (grid.abs().amax(-1) < 0.98)
            signal = F.grid_sample(
                torch.cat((images, dx, dy), 1),
                grid.clamp(-1, 1),
                padding_mode='border',
                align_corners=False,
            )
            residual = signal[:, 0] - ref[neighbors]
            residual = residual - (
                (residual * valid).sum(-1, keepdim=True) / valid.sum(-1, keepdim=True).clamp_min(1)
            )
            weight = valid / (1 + (residual.detach() / 0.06).square())
            gx = signal[:, 1] * focal[:, 0, None, None]
            gy = signal[:, 2] * focal[:, 1, None, None]
            jac = rotation_jacobian(xy, gx, gy)
            delta = self._rotation_step(jac, residual, weight, level, 0.035)
            rotation = rotation @ rotation_update(delta)
            rotation = rotation[:1].transpose(1, 2) @ rotation
        if photos.get('native_gray'):
            rotation = self._native_update(photos, rotation, k)
        return rotation


class CameraEncoder(nn.Module):
    """Exchange positioned image patches across views and read out each camera."""

    def __init__(self, dim):
        super().__init__()
        layers = []
        previous = 3
        for width in (dim // 4, dim // 2, dim, dim):
            layers.extend(
                [
                    nn.Conv2d(previous, width, 3, stride=2, padding=1, bias=False),
                    nn.GroupNorm(4, width),
                    nn.GELU(),
                ]
            )
            previous = width
        self.features = nn.Sequential(*layers)
        self.position = nn.Linear(4, dim)
        self.reference = nn.Parameter(torch.randn(dim) * 0.02)
        self.descriptor = nn.Linear(dim, 32)
        self.attention = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    dim,
                    4,
                    3 * dim,
                    dropout=0.0,
                    activation='gelu',
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(3)
            ]
        )
        self.readout = nn.Sequential(
            nn.LayerNorm(dim * 2), nn.Linear(dim * 2, dim), nn.GELU(), nn.Linear(dim, 13)
        )
        self.register_buffer('identity6', torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))

    def forward(self, previews, sizes, return_matches=False):
        groups = {}
        for index, image in enumerate(previews):
            groups.setdefault(tuple(image.shape), []).append(index)
        features = [None] * len(previews)
        for indices in groups.values():
            batch = torch.stack([previews[i] for i in indices]).to(sizes.device)
            maps = F.adaptive_avg_pool2d(self.features(batch), (6, 6))
            for index, feature in zip(indices, maps):
                features[index] = feature
        feat = torch.stack(features).flatten(2).transpose(1, 2)
        n, patches, dim = feat.shape
        axis = (torch.arange(6, device=sizes.device) + 0.5) / 6 - 0.5
        y, x = torch.meshgrid(axis, axis, indexing='ij')
        xy = torch.stack((x, y), -1).reshape(1, patches, 2)
        aspect = sizes / sizes.amax(1, keepdim=True)
        location = torch.cat((xy * aspect[:, None], aspect[:, None].expand(-1, patches, -1)), -1)
        ref = (torch.arange(n, device=sizes.device) == 0).to(feat.dtype)
        tokens = (
            feat
            + self.position(location)
            + feat.mean(1, keepdim=True)
            + ref[:, None, None] * self.reference
        )
        tokens = tokens.reshape(1, n * patches, dim)
        for attention in self.attention:
            tokens = attention(tokens)
        pooled = tokens.reshape(n, patches, dim).mean(1)
        values = self.readout(torch.cat((pooled, pooled[:1].expand_as(pooled)), -1))
        rotation = rotation_6d(values[:, :6].float() + self.identity6)
        rotation = rotation[:1].transpose(-1, -2) @ rotation
        focal = sizes.amax(1, keepdim=True) * (0.7 * torch.exp(1.6 * values[:, 6:8].tanh()))
        center = (sizes - 1) * 0.5 + 0.15 * sizes * values[:, 8:10].tanh()
        gains = torch.exp(0.7 * values[:, 10:13].tanh())
        k = torch.cat((focal, center), -1)
        descriptor = F.normalize(self.descriptor(feat).reshape(n * patches, -1), dim=-1)
        similarity = 15 * (descriptor @ descriptor.T)
        ids = torch.arange(n, device=sizes.device).repeat_interleave(patches)
        same_view = ids[:, None] == ids[None, :]
        points = (xy + 0.5) * sizes[:, None] - 0.5
        rays = patch_rays(points, k, rotation)
        cameras = refine_rotations(rotation, rays, similarity, same_view), k, gains
        if return_matches:
            return cameras, (similarity, same_view, points)
        return cameras


class PinholeSource(NativePhotoSource):
    """Backproject each output tile once and skip cameras outside its angular extent."""

    def _image(self, index):
        if 'native_images' in self.sample:
            return self.sample['native_images'][index]
        return super()._image(index)

    def candidates(self, region, size, device):
        for i, u, v, valid, footprint in self._projections(region, size, device):
            original, grid = self.native_grid(i, u, v, valid, device, margin=3)
            yield i, original, grid, footprint

    def _projections(self, region, size, device):
        top, left, h, w = region
        ph, pw = size
        sizes, k, rotation = (self.sample[key] for key in ('image_size', 'camera_params', 'poses'))
        lat = (
            0.5 - (torch.arange(top, top + h, device=device).float().clamp(0, ph - 1) + 0.5) / ph
        ) * math.pi
        lon = (
            (torch.arange(left, left + w, device=device).remainder(pw).float() + 0.5) / pw - 0.5
        ) * (2 * math.pi)
        yy, xx = torch.meshgrid(lat, lon, indexing='ij')
        rays = torch.stack((yy.cos() * xx.sin(), -yy.sin(), yy.cos() * xx.cos()), -1)
        # A conservative cap includes every ray even across the longitude wrap.
        with torch.no_grad():
            corner = torch.maximum(k[:, 2:4].abs(), (sizes - k[:, 2:4]).abs()) / k[:, :2]
            radius = corner.norm(dim=-1).atan() + math.pi * ((h + 1) / (2 * ph) + (w + 1) / pw)
            forward = rotation[:, :, 2]
            visible = forward @ rays[h // 2, w // 2] >= radius.clamp(max=math.pi).cos() - 1e-5
        for i in visible.nonzero().flatten().tolist():
            local = rays @ rotation[i]
            z = local[..., 2]
            xy = local[..., :2] / z.clamp_min(1e-5).unsqueeze(-1) * k[i, :2] + k[i, 2:4]
            edge = torch.minimum((xy + 0.5) / sizes[i], 1 - (xy + 0.5) / sizes[i]).amin(dim=-1)
            valid = (edge >= 0) & (z > 0)
            if bool(valid.any()):
                weight = (0.5 - 0.5 * (math.pi * (edge / 0.10).clamp(0, 1)).cos()).clamp_min(
                    0.001
                ) * valid
                yield i, xy[..., 0][None, None], xy[..., 1][None, None], valid[None, None], weight[
                    None, None
                ]


class JointPanorama(nn.Module):
    contract = 'joint_pinhole_panorama_v2'
    preview_only_contract = 'joint_pinhole_panorama_v1'

    def __init__(self, dim=96, preview_edge=320):
        super().__init__()
        if dim < 16 or dim % 16:
            raise ValueError('Camera width must be a multiple of 16')
        if preview_edge < 32:
            raise ValueError('Preview long edge must be at least 32')
        self.preview_edge = preview_edge
        self.camera = CameraEncoder(dim)
        self.alignment = PhotometricAlignment()
        # Candidates compete using their own native RGB, overlap mean, and difference.
        self.seam = nn.Sequential(nn.Conv2d(10, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 3, 1))
        # Start the local warp at zero source-pixel displacement.
        nn.init.zeros_(self.seam[-1].weight[1:])
        nn.init.zeros_(self.seam[-1].bias[1:])
        self.finish = nn.Sequential(nn.Conv2d(7, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 3, 1))
        nn.init.zeros_(self.finish[-1].weight)
        nn.init.zeros_(self.finish[-1].bias)

    def encode(self, photos, return_matches=False):
        cameras, matches = self.camera(
            photos['previews'], photos['image_size'], return_matches=True
        )
        rotations, k, gains = cameras
        cameras = self.alignment(photos, rotations, k), k, gains
        return (cameras, matches) if return_matches else cameras

    def source(self, photos, cameras):
        rotations, intrinsics, _ = cameras
        return PinholeSource(
            dict(photos, poses=rotations, camera_params=intrinsics), cache_frames=4
        )

    @staticmethod
    def sample_color(original, grid, gain):
        rgb = F.grid_sample(original, grid, align_corners=False, padding_mode='border')
        linear = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).pow(2.4)) * gain
        return torch.where(
            linear <= 0.0031308,
            12.92 * linear,
            1.055 * linear.clamp_min(0.0031308).pow(1 / 2.4) - 0.055,
        )

    def render(self, source, gains, region, size=OUTPUT_SIZE, *, overlaps=False):
        top, left, h, w = region
        # One pixel for each 3x3 head. Halo rays wrap at ±180 degrees.
        halo = 2
        expanded = (top - halo, left - halo, h + 2 * halo, w + 2 * halo)
        total = gains.new_zeros((1, 1, *expanded[2:]))
        count = torch.zeros_like(total, dtype=torch.int32)
        summed = gains.new_zeros((1, 3, *expanded[2:]))
        views = []
        for i, original, grid, footprint in source.candidates(expanded, size, gains.device):
            gain = gains[i, :, None, None]
            color = self.sample_color(original, grid, gain)
            views.append((color, footprint, original, grid, gain))
            summed = summed + color * footprint
            total = total + footprint
            count += footprint > 0
        if not views:
            empty = summed[:, :, :h, :w]
            mask = total[:, :, :h, :w] > 0
            return (empty, mask, mask) if overlaps else (empty, mask)
        mean = summed / total.clamp_min(1e-8)
        mass = torch.zeros_like(total)
        blended = torch.zeros_like(mean)
        deviation = torch.zeros_like(mean)
        for color, footprint, original, grid, gain in views:
            delta = (color - mean).abs()
            evidence = torch.cat((color, mean, delta, footprint), 1)
            adjustment = self.seam(evidence * (footprint > 0)).tanh()
            weight = footprint * (8 * adjustment[:, :1]).exp()
            if len(views) > 1:
                # For the final color, warp the original pixels directly. Offsets
                # apply only in overlaps and are bounded in native source pixels.
                sh, sw = original.shape[-2:]
                offset = adjustment[:, 1:] * (count > 1) * footprint
                offset = offset.permute(0, 2, 3, 1) * grid.new_tensor([6 / sw, 6 / sh])
                color = self.sample_color(original, grid + offset, gain)
            mass = mass + weight
            blended = blended + weight * color
            deviation = deviation + (color - mean).abs() * weight
        covered = mass > 0
        blended = blended / mass.clamp_min(1e-8)
        evidence = torch.cat((blended, deviation / mass.clamp_min(1e-8), total.clamp(max=1)), 1)
        rgb = (blended + 0.05 * self.finish(evidence).tanh()).clamp(0, 1) * covered
        interior = (..., slice(halo, halo + h), slice(halo, halo + w))
        result = rgb[interior], covered[interior]
        if overlaps:
            return result[0], result[1], (count > 1)[interior]
        return result

    @torch.no_grad()
    def render_image(self, photos, cameras, tile=384):
        """Return a CPU uint8 HWC RGBA tensor. Only a tile of float RGB lives on the device."""
        if tile < 1:
            raise ValueError('Output tile size must be positive')
        source = self.source(photos, cameras)
        h, w = OUTPUT_SIZE
        pixels = torch.empty((h, w, 4), dtype=torch.uint8, device='cpu')
        for top in range(0, h, tile):
            for left in range(0, w, tile):
                rh, rw = min(tile, h - top), min(tile, w - left)
                rgb, mask = self.render(source, cameras[2], (top, left, rh, rw), OUTPUT_SIZE)
                rgba = torch.cat((rgb, mask.float()), dim=1)
                pixels[top : top + rh, left : left + rw].copy_(
                    rgba[0].permute(1, 2, 0).mul(255).round().byte()
                )
        return pixels

    def forward(self, photos, region=None, size=OUTPUT_SIZE):
        """model.eval()(photos) exports one 6000 x 12000 RGBA image. A region keeps RGB differentiable."""
        if not isinstance(photos, dict):
            from ..data.joint_photos import load_photos, tensor_photos

            photos = list(photos)
            device = self.camera.reference.device
            if photos and torch.is_tensor(photos[0]):
                photos = tensor_photos(photos, self.preview_edge, device)
            else:
                photos = load_photos(photos, self.preview_edge, device)
        cameras = self.encode(photos)
        if region is None:
            return self.render_image(photos, cameras)
        rgb, coverage = self.render(self.source(photos, cameras), cameras[2], region, size)
        return rgb, coverage, cameras
