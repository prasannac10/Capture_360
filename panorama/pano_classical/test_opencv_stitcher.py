import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from panorama.pano_classical.opencv_stitcher import stitch_perspective_files


class PerspectiveStitcherTests(unittest.TestCase):
    def test_native_compositing_is_not_enlarged_to_requested_output_and_keeps_frames(self):
        paths = [f'frame_{index}.jpg' for index in range(30)]
        frame = np.full((48, 64, 3), 100, dtype=np.uint8)
        detector = Mock()
        detector.detect.return_value = [object()] * 8
        stitcher = Mock()
        stitcher.stitch.return_value = (cv2.Stitcher_OK, frame)
        with (patch('cv2.imread', return_value=frame),
              patch('cv2.ORB_create', return_value=detector),
              patch('cv2.Stitcher_create', return_value=stitcher),
              patch('cv2.imwrite', return_value=True)):
            result = stitch_perspective_files(paths, 'unused.png', (12000, 6000))
        stitcher.setCompositingResol.assert_called_once_with(-1)
        self.assertEqual(len(stitcher.stitch.call_args.args[0]), 30)
        self.assertEqual(result.shape, frame.shape)

    def test_requested_size_is_a_maximum_and_only_downscales(self):
        paths = ['frame_a.jpg', 'frame_b.jpg']
        frame = np.full((48, 64, 3), 100, dtype=np.uint8)
        detector = Mock()
        detector.detect.return_value = [object()] * 8
        stitcher = Mock()
        stitcher.stitch.return_value = (cv2.Stitcher_OK, frame)
        with (patch('cv2.imread', return_value=frame),
              patch('cv2.ORB_create', return_value=detector),
              patch('cv2.Stitcher_create', return_value=stitcher),
              patch('cv2.imwrite', return_value=True)):
            result = stitch_perspective_files(paths, 'unused.png', (32, 24))
        self.assertEqual(result.shape, (24, 32, 3))


if __name__ == '__main__':
    unittest.main()
