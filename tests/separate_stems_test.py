"""The WAV reading of tools/separate_stems.py (numpy, no PyTorch). Run: python3 tests/separate_stems_test.py"""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / 'tools'))
import separate_stems as s  # noqa: E402

try:
    import numpy as np
except ImportError:
    np = None


def wav(kind, bits, channels, frames, rate=44100, extensible=False):
    """A WAV file's bytes; frames: one tuple of raw sample bytes per channel per frame"""
    block = channels * bits // 8
    fmt = struct.pack('<HHIIHH', 0xFFFE if extensible else kind, channels, rate, rate * block, block, bits)
    if extensible:
        fmt += struct.pack('<HHI', 22, bits, 0) + struct.pack('<H', kind) + bytes(14)
    data = b''.join(b''.join(f) for f in frames)
    if len(data) % 2:
        data += b'\0'
    body = b'WAVE' + b'fmt ' + struct.pack('<I', len(fmt)) + fmt + b'LIST' + struct.pack('<I', 4) + b'INFO'
    body += b'data' + struct.pack('<I', len(b''.join(b''.join(f) for f in frames))) + data
    return b'RIFF' + struct.pack('<I', len(body)) + body


@unittest.skipIf(np is None, 'needs numpy')
class ReadWav(unittest.TestCase):
    def read(self, data):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'x.wav'
            path.write_bytes(data)
            return s.read_wav(path)

    def test_16_bit_stereo_is_averaged(self):
        x, rate = self.read(wav(1, 16, 2, [(struct.pack('<h', 16384), struct.pack('<h', -8192))], rate=48000))
        self.assertEqual(rate, 48000)
        self.assertEqual(x.tolist(), [0.125])

    def test_24_bit_negative_and_positive(self):
        three = lambda v: (v & 0xFFFFFF).to_bytes(3, 'little')  # noqa: E731
        x, _ = self.read(wav(1, 24, 1, [(three(-4194304),), (three(4194304),)]))
        self.assertEqual(x.tolist(), [-0.5, 0.5])

    def test_float_and_extensible(self):
        x, _ = self.read(wav(3, 32, 1, [(struct.pack('<f', 0.25),), (struct.pack('<f', -1.0),)], extensible=True))
        self.assertEqual(x.tolist(), [0.25, -1.0])
        x, _ = self.read(wav(3, 64, 1, [(struct.pack('<d', 0.75),)]))
        self.assertEqual(x.tolist(), [0.75])

    def test_round_trip_with_write_wav(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'y.wav'
            s.write_wav(path, np.array([0.5, -0.5, 0.0], dtype=np.float32), 22050)
            x, rate = s.read_wav(path)
        self.assertEqual(rate, 22050)
        self.assertTrue(np.allclose(x, [0.5, -0.5, 0.0], atol=1e-4))

    def test_unsupported(self):
        with self.assertRaises(ValueError):
            self.read(wav(1, 8, 1, [(b'\x80',)]))
        with self.assertRaises(ValueError):
            self.read(b'RIFF\0\0\0\0WAVEjunk')


if __name__ == '__main__':
    unittest.main()
