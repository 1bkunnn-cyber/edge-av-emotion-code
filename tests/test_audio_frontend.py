"""Compile the released C frontend and test PCM/raw-MFCC/quantized contracts."""
import ctypes
import importlib.util
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('sensor_preparation', ROOT / 'scripts/prepare_sensor_cache.py')
preparation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preparation)


class AudioNormalizationTests(unittest.TestCase):
    def test_normalization_uses_supplied_training_statistics_and_pads(self):
        raw = np.full((2, 10, 156), 8, np.float32)
        actual = preparation.normalize_audio(raw, np.zeros(10, np.float32), np.ones(10, np.float32))
        self.assertEqual(actual.shape, (2, 1, 10, 160))
        np.testing.assert_array_equal(actual[..., :156], 1)
        np.testing.assert_array_equal(actual[..., 156:], 0)
        with self.assertRaises(ValueError):
            preparation.normalize_audio(raw, np.zeros(10), np.zeros(10))


@unittest.skipUnless(shutil.which('gcc'), 'GCC required; Linux CI executes the C frontend tests')
class CFrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        library = Path(cls.temp.name) / 'audio.so'
        subprocess.run(['gcc', '-std=c99', '-Wall', '-Wextra', '-Werror', '-O2', '-shared', '-fPIC',
                        str(ROOT / 'edge/frontend/edge_audio.c'), '-o', str(library), '-lm'], check=True)
        cls.lib = ctypes.CDLL(str(library))
        cls.lib.edge_audio_workspace_size.restype = ctypes.c_size_t
        cls.size = cls.lib.edge_audio_workspace_size()
        cls.lib.edge_audio_compute.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        cls.lib.edge_audio_compute.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls):
        # Windows cannot remove a loaded DLL; this test runs on Linux CI.
        cls.temp.cleanup()

    def compute(self, samples=57600):
        workspace = ctypes.create_string_buffer(self.size)
        pcm = np.zeros(57600, np.int16)
        mean, std = np.zeros(10, np.float32), np.ones(10, np.float32)
        output, raw = np.empty((10, 160), np.int8), np.empty((10, 156), np.float32)
        status = self.lib.edge_audio_compute(workspace, self.size, pcm.ctypes.data, samples,
                    mean.ctypes.data, std.ctypes.data, output.ctypes.data, raw.ctypes.data)
        return status, output, raw

    def test_silence_is_finite_and_quantization_matches_python(self):
        status, output, raw = self.compute()
        self.assertEqual(status, 0)
        self.assertTrue(np.isfinite(raw).all())
        normalized = preparation.normalize_audio(raw[None], np.zeros(10, np.float32), np.ones(10, np.float32))[0, 0]
        reference = np.clip(np.floor(normalized * 128 + .5), -128, 127).astype(np.int8)
        np.testing.assert_array_equal(output, reference)
        np.testing.assert_array_equal(output[:, 156:], 0)

    def test_incorrect_pcm_length_is_rejected(self):
        self.assertNotEqual(self.compute(samples=57599)[0], 0)


if __name__ == '__main__':
    unittest.main()
