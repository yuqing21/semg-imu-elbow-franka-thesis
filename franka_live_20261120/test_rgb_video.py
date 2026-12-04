"""Synthetic encoder check; does not open camera or robot hardware."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multimodal_dataset_recorder.rgb_video import RgbVideoRecorder


class RgbVideoTest(unittest.TestCase):
    def test_video_color_and_timestamp_alignment(self):
        import cv2
        import numpy as np
        with tempfile.TemporaryDirectory() as directory:
            recorder = RgbVideoRecorder(directory, cv2, fps=30)
            red = np.zeros((64, 64, 3), dtype=np.uint8)
            red[:, :, 0] = 255  # Source is RGB, not OpenCV BGR.
            for i, timestamp in enumerate((100., 100.04, 100.14, 100.20)):
                recorder.add(red, timestamp, i, i * 40.)
            recorder.close()
            recorder.close()
            root = Path(directory)
            with (root / 'rgb_frames.csv').open(encoding='utf-8') as handle:
                rows = list(csv.DictReader(handle))
            self.assertGreaterEqual(len(rows), 6)
            self.assertTrue(any(row['repeated_source_frame'] == '1' for row in rows))
            for i, row in enumerate(rows):
                target = float(row['video_host_monotonic_s'])
                self.assertAlmostEqual(target, 100. + i / 30, places=7)
                self.assertLessEqual(float(row['source_host_monotonic_s']), target + 1e-8)
            metadata = json.loads((root / 'rgb_video_metadata.json').read_text())
            self.assertEqual(metadata['source_frames'], 4)
            self.assertEqual(metadata['video_frames'], len(rows))
            capture = cv2.VideoCapture(str(root / 'rgb_video.mp4'))
            try:
                count = 0
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    self.assertGreater(float(frame[:, :, 2].mean()), 230.)
                    self.assertLess(float(frame[:, :, 0].mean()), 20.)
                    count += 1
                self.assertEqual(count, len(rows))
            finally:
                capture.release()
            with self.assertRaises(FileExistsError):
                RgbVideoRecorder(directory, cv2)


if __name__ == '__main__':
    unittest.main()
