"""Small offline checks for the optional Honey backends. No model download."""

import hashlib
import importlib.util
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
HAVE_MLX = importlib.util.find_spec("mlx_lm") is not None
HAVE_GGUF = importlib.util.find_spec("gguf") is not None


@unittest.skipUnless(HAVE_NUMPY, "install an optional Honey runtime")
class PortableCodecTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from honey_runtime.packed import PackedWeights, _codec

        # Zero is a valid rank on the first nonzero shell. Each 512-wide row
        # has 32 codes at 50 bits each. Use uneven blocks to test offsets.
        r = PackedWeights.__new__(PackedWeights)
        r.specs = {"test": {"shape": [7, 512], "k_g": 7, "max_r2": 70, "packed_bits": 50}}
        r.arrays = {"test.packed": np.zeros(7 * 200, dtype=np.uint8),
                    "test.row_s": np.arange(1, 8, dtype=np.float16)}
        r.unpack = _codec()
        r.workers = 3
        r._pool = ThreadPoolExecutor(max_workers=r.workers)
        self.addCleanup(r.close)
        self.reader = r

    def test_known_directions(self):
        from honey_runtime.packed import signs
        expected = "5e049a9f450258af8a2695a8fd5ca32ad21c49bddd50bbb4fc0665fb1b1a3872"
        self.assertEqual(hashlib.sha256(signs("lm_head.weight", 6656).tobytes()).hexdigest(), expected)

    def test_decode_range_and_error(self):
        import numpy as np
        q, g, scale = self.reader.decode("test", 1, 6)
        self.assertEqual(q.shape, (5, 512))
        np.testing.assert_array_equal((q.astype(int).reshape(-1, 16)**2).sum(1), 8)
        self.assertFalse(g.any())
        np.testing.assert_array_equal(scale, [2, 3, 4, 5, 6])
        self.reader.arrays["test.packed"][200:400] = 255
        with self.assertRaisesRegex(ValueError, "Invalid packed code"):
            self.reader.decode("test", 1, 2)
        self.reader.decode("test", 2, 3)
        with self.assertRaises(ValueError):
            self.reader.decode("test", 0, 8)

    def test_untrusted_manifest(self):
        from honey_runtime.packed import verify
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "SHA256SUMS.txt").write_bytes(b"")
            with self.assertRaises(ValueError):
                verify(root)

    def reference(self):
        import numpy as np
        from honey_runtime.packed import CENTROIDS, signs
        q, _, scale = self.reader.decode("test", 0, 7)
        w = q.astype(np.float32) * (4 * CENTROIDS[7][0] / np.sqrt(8))
        matrix = np.ones((1, 1))
        for _ in range(9):
            matrix = np.block([[matrix, matrix], [matrix, -matrix]])
        return (w @ matrix) * (scale[:, None] / np.sqrt(512)) * signs("test.weight", 512)

    @unittest.skipUnless(HAVE_MLX, "install requirements-mlx.txt")
    def test_mlx_projection(self):
        import mlx.core as mx
        import numpy as np
        from honey_runtime.mlx import PackedLinear
        x = np.random.default_rng(0).normal(size=(2, 3, 512)).astype(np.float32)
        out = PackedLinear(self.reader, "test")(mx.array(x))
        np.testing.assert_allclose(np.asarray(out), x @ self.reference().T, rtol=2e-5, atol=2e-4)

    @unittest.skipUnless(HAVE_GGUF, "install requirements-gguf.txt")
    def test_inverse_rotation(self):
        import numpy as np
        from honey_runtime.export_gguf import restore
        restored = restore(self.reader, "test", 1, 6)
        np.testing.assert_allclose(restored, self.reference()[1:6], rtol=2e-6, atol=2e-6)

    @unittest.skipUnless(HAVE_GGUF, "install requirements-gguf.txt")
    def test_rope_pairs_stay_within_heads(self):
        from unittest.mock import patch
        import numpy as np
        import gguf
        from honey_runtime.export_gguf import rows_to_gguf

        self.reader.config = {"text_config": {"head_dim": 4}}
        rows = np.broadcast_to(np.arange(8, dtype=np.float32)[:, None], (8, 32)).copy()
        with patch("honey_runtime.export_gguf.restore", return_value=rows):
            for projection in ("q_proj", "k_proj", "v_proj"):
                out = rows_to_gguf(self.reader, "test." + projection, 0, 8,
                                   gguf.GGMLQuantizationType.F32)
                expected = range(8) if projection == "v_proj" else [0, 2, 1, 3, 4, 6, 5, 7]
                np.testing.assert_array_equal(out[:, 0], list(expected))
