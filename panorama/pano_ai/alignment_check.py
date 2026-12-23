"""Independent image correspondence checks for predicted pinhole cameras."""
import cv2
import numpy as np
from PIL import Image

from panorama.stitching.capture import CV_BASIS
from .data.source_image import read_rgb


def _world_rays(points, frame):
    fx, fy, cx, cy = frame.intrinsics
    rays = np.column_stack(((points[:, 0] - cx) / fx, (points[:, 1] - cy) / fy, np.ones(len(points))))
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return rays @ (CV_BASIS @ np.asarray(frame.rotation) @ CV_BASIS).T


def _has_verified_ring(frames, neighbours):
    """A loop of verified overlaps must wind once around the output equator."""
    headings = {}
    for i, f in enumerate(frames):
        corners = np.array([[0, 0], [f.width-1, 0], [0, f.height-1], [f.width-1, f.height-1]])
        ys = _world_rays(corners, f)[:, 1]
        if ys.min() <= 0 <= ys.max():
            forward = _world_rays(np.array([f.intrinsics[2:]]), f)[0]
            headings[i] = np.arctan2(forward[0], forward[2])
    unwrapped = {}
    for start in headings:
        if start in unwrapped:
            continue
        unwrapped[start] = headings[start]
        pending = [start]
        while pending:
            i = pending.pop()
            for j in neighbours[i].intersection(headings):
                step = (headings[j] - headings[i] + np.pi) % (2*np.pi) - np.pi
                if np.isclose(abs(step), np.pi):
                    continue  # An antipodal edge has no unique direction around the ring.
                proposed = unwrapped[i] + step
                if j not in unwrapped:
                    unwrapped[j] = proposed
                    pending.append(j)
                elif abs(proposed - unwrapped[j]) > np.pi:
                    return True
    return False


def check_overlaps(capture, output_width, max_error_px, strict):
    """Check image-derived correspondences without updating the learned cameras."""
    detector = cv2.SIFT_create(nfeatures=1800)
    features = []
    for frame in capture.frames:
        with read_rgb(capture.image_path(frame), upright=True) as image:
            image.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
            keys, descriptors = detector.detectAndCompute(np.asarray(image.convert('L')), None)
            if len(keys) < 12:
                if strict:
                    raise ValueError(f'Insufficient texture to verify learned rotation for {frame.name}')
                features.append(None)
                continue
            scale = np.array([frame.width / image.width, frame.height / image.height])
            # Recover native pixel centres after downsizing for feature detection.
            points = (np.array([key.pt for key in keys]) + .5) * scale - .5
            matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))
            matcher.add([descriptors])
            matcher.train()
            features.append((points, descriptors, matcher, scale))
    neighbours = [set() for _ in features]
    pairs = []
    for j, feature in enumerate(features):
        if feature is None:
            continue
        points_j, _, matcher, scale_j = feature
        for i in range(j):
            if features[i] is None:
                continue
            points_i, descriptors, _, scale_i = features[i]
            matches = [m for m, n in matcher.knnMatch(descriptors, k=2) if m.distance < .72 * n.distance]
            if len(matches) < 12:
                continue
            a = points_i[[m.queryIdx for m in matches]]
            b = points_j[[m.trainIdx for m in matches]]
            # This transform only rejects false descriptor matches. The render
            # uses the learned predictions exactly as supplied.
            _, inliers = cv2.findHomography(a / scale_i, b / scale_j, cv2.RANSAC, 2.)
            if inliers is None or inliers.sum() < max(12, .45 * len(matches)):
                continue
            a, b = a[inliers.ravel() != 0], b[inliers.ravel() != 0]
            frames = capture.frames[i], capture.frames[j]
            fractions = [cv2.contourArea(cv2.convexHull(points.astype(np.float32))) / (f.width * f.height)
                         for points, f in zip((a, b), frames)]
            if min(fractions) < .005:
                continue
            ra, rb = _world_rays(a, frames[0]), _world_rays(b, frames[1])
            angle = np.arctan2(np.linalg.norm(np.cross(ra, rb), axis=1), (ra * rb).sum(axis=1))
            error_px = float(np.percentile(angle, 90) * output_width / (2 * np.pi))
            if np.isfinite(error_px) and error_px <= max_error_px:
                neighbours[i].add(j)
                neighbours[j].add(i)
            elif strict:
                raise ValueError(f'Learned rotation check failed for {frames[0].name} and '
                                 f'{frames[1].name}: p90 overlap error {error_px:.3f} '
                                 f'equatorial pixels exceeds {max_error_px:g}')
            pairs.append(dict(frames=[i, j], matches=len(a), p90_equatorial_px=error_px))
    connected, pending = {0}, [0]
    while pending:
        unseen = neighbours[pending.pop()] - connected
        pending.extend(unseen)
        connected.update(unseen)
    if strict and len(connected) != len(features):
        missing = [frame.name for i, frame in enumerate(capture.frames) if i not in connected]
        raise ValueError(f'Cannot verify learned rotations across the full photo set. Disconnected: {missing}')
    ring = _has_verified_ring(capture.frames, neighbours)
    if strict and not ring:
        raise ValueError('Verified photo overlaps do not close a 360-degree ring around the reference view')
    return dict(pairs=pairs, all_frames_connected=len(connected) == len(features),
                verified_360_loop=ring)
