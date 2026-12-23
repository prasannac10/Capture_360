"""Experimental permutation-invariant photo-set to equirectangular model."""

import torch
from torch import nn
from torch.nn import functional as F

from .decoder import PanoramaConv2d, ResidualBlock


class SetToPanorama(nn.Module):
    """Predict a low-resolution full-sphere panorama from an unordered photo set.

    This baseline learns image placement implicitly from final panorama labels;
    it does not consume camera poses or perform explicit geometric registration.
    """

    contract = 'unordered_photo_set_to_panorama_v1'

    def __init__(self, channels=32, output_size=(256, 512)):
        super().__init__()
        if channels < 8 or channels % 8:
            raise ValueError('channels must be a positive multiple of 8 and at least 8')
        if len(output_size) != 2 or min(output_size) < 32 or output_size[1] != 2 * output_size[0]:
            raise ValueError('output_size must be a 2:1 panorama with dimensions >=32')
        self.output_size = tuple(output_size)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, channels, 5, stride=2, padding=2),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels * 2, 3, stride=2, padding=1),
            nn.GroupNorm(8, channels * 2),
            nn.GELU(),
            nn.Conv2d(channels * 2, channels * 4, 3, stride=2, padding=1),
            nn.GroupNorm(8, channels * 4),
            nn.GELU(),
            nn.Conv2d(channels * 4, channels * 4, 3, stride=2, padding=1),
            nn.GroupNorm(8, channels * 4),
            nn.GELU(),
        )
        feature_channels = channels * 4
        self.image_score = nn.Conv2d(feature_channels, 1, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(feature_channels * 2, channels * 4, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels * 4, channels * 2, 3, padding=1),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            ResidualBlock(channels * 2),
            ResidualBlock(channels * 2),
            ResidualBlock(channels * 2),
        )
        self.output = nn.Sequential(
            PanoramaConv2d(channels * 2, channels, 3, padding=1),
            nn.GELU(),
            PanoramaConv2d(channels, 3, 3, padding=1),
        )

    def forward(self, images, image_mask=None, output_size=None):
        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError('images must have shape [batch, images, 3, height, width]')
        batch, count, channels, height, width = images.shape
        if count < 1 or min(height, width) < 32:
            raise ValueError('Each scene needs at least one image of size >=32x32')
        if image_mask is None:
            image_mask = torch.ones((batch, count), dtype=torch.bool, device=images.device)
        if image_mask.shape != (batch, count) or not image_mask.any(dim=1).all():
            raise ValueError('image_mask must select at least one image per scene')

        features = self.encoder(images.reshape(batch * count, channels, height, width))
        _, feature_channels, feature_height, feature_width = features.shape
        features = features.reshape(batch, count, feature_channels, feature_height, feature_width)
        scores = self.image_score(features.reshape(
            batch * count, feature_channels, feature_height, feature_width
        )).reshape(batch, count, 1, feature_height, feature_width)
        scores = scores.masked_fill(~image_mask[:, :, None, None, None], torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=1)
        attended = (features * weights).sum(dim=1)
        masked_features = features.masked_fill(
            ~image_mask[:, :, None, None, None], torch.finfo(features.dtype).min
        )
        maximum = masked_features.max(dim=1).values
        panorama_features = self.fuse(torch.cat((attended, maximum), dim=1))
        panorama_features = F.interpolate(panorama_features, size=(32, 64), mode='bilinear',
                                          align_corners=False)
        panorama_features = self.refine(panorama_features)
        size = tuple(output_size or self.output_size)
        if len(size) != 2 or min(size) < 32 or size[1] != 2 * size[0]:
            raise ValueError('output_size must be a 2:1 panorama with dimensions >=32')
        panorama_features = F.interpolate(panorama_features, size=size, mode='bilinear',
                                          align_corners=False)
        return torch.sigmoid(self.output(panorama_features))
