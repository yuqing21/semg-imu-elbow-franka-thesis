from __future__ import annotations

import struct
import unittest

from protocol import (
    FrameStreamParser,
    MotionSample,
    QuaternionSample,
    make_read_register_command,
    parse_motion_frame,
    parse_quaternion_frame,
)


def quaternion_frame(values: tuple[int, int, int, int]) -> bytes:
    frame = bytearray(20)
    frame[:4] = bytes((0x55, 0x71, 0x51, 0x00))
    struct.pack_into("<hhhh", frame, 4, *values)
    return bytes(frame)


def register_motion_frame(values: tuple[int, int, int, int, int, int]) -> bytes:
    frame = bytearray(20)
    frame[:4] = bytes((0x55, 0x71, 0x34, 0x00))
    struct.pack_into("<hhhhhh", frame, 4, *values)
    return bytes(frame)


def realtime_motion_frame(values: tuple[int, int, int, int, int, int]) -> bytes:
    frame = bytearray(20)
    frame[:2] = bytes((0x55, 0x61))
    struct.pack_into("<hhhhhh", frame, 2, *values)
    return bytes(frame)


class ProtocolTests(unittest.TestCase):
    def test_read_quaternion_command(self) -> None:
        self.assertEqual(make_read_register_command(0x51), b"\xff\xaa\x27\x51\x00")

    def test_read_motion_command(self) -> None:
        self.assertEqual(make_read_register_command(0x34), b"\xff\xaa\x27\x34\x00")

    def test_parse_quaternion(self) -> None:
        sample = parse_quaternion_frame(quaternion_frame((16384, -8192, 4096, -2048)))
        self.assertEqual(sample, QuaternionSample(0.5, -0.25, 0.125, -0.0625))

    def test_ignores_other_register_response(self) -> None:
        frame = bytearray(quaternion_frame((1, 2, 3, 4)))
        frame[2] = 0x3A
        self.assertIsNone(parse_quaternion_frame(bytes(frame)))

    def test_parse_register_motion(self) -> None:
        sample = parse_motion_frame(
            register_motion_frame((16384, -8192, 4096, 16384, -8192, 4096))
        )
        self.assertIsInstance(sample, MotionSample)
        assert sample is not None
        self.assertAlmostEqual(sample.acceleration_x_m_s2, 8.0 * 9.80665)
        self.assertAlmostEqual(sample.acceleration_y_m_s2, -4.0 * 9.80665)
        self.assertAlmostEqual(sample.acceleration_z_m_s2, 2.0 * 9.80665)
        self.assertAlmostEqual(sample.angular_velocity_x_deg_s, 1000.0)
        self.assertAlmostEqual(sample.angular_velocity_y_deg_s, -500.0)
        self.assertAlmostEqual(sample.angular_velocity_z_deg_s, 250.0)

    def test_parse_realtime_motion(self) -> None:
        sample = parse_motion_frame(realtime_motion_frame((0, 0, 2048, 0, 0, -2048)))
        assert sample is not None
        self.assertAlmostEqual(sample.acceleration_z_m_s2, 9.80665)
        self.assertAlmostEqual(sample.angular_velocity_z_deg_s, -125.0)

    def test_motion_parser_ignores_other_register_response(self) -> None:
        self.assertIsNone(parse_motion_frame(quaternion_frame((1, 2, 3, 4))))

    def test_parser_reassembles_fragmented_frame(self) -> None:
        parser = FrameStreamParser()
        frame = quaternion_frame((100, 200, 300, 400))
        self.assertEqual(parser.feed(b"noise" + frame[:7]), [])
        self.assertEqual(parser.feed(frame[7:]), [frame])

    def test_parser_handles_back_to_back_frames(self) -> None:
        parser = FrameStreamParser()
        first = quaternion_frame((1, 2, 3, 4))
        second = quaternion_frame((5, 6, 7, 8))
        self.assertEqual(parser.feed(first + second), [first, second])


if __name__ == "__main__":
    unittest.main()
