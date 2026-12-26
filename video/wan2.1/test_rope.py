import math
import unittest
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
from wan import rope
from wan.layers import WanSelfAttention


def reference(qkv, norm_q, norm_k, grid, d):
    q, k, _ = mx.split(qkv, 3, axis=-1)
    shape = (*qkv.shape[:2], -1, d)
    return (
        rope.rope_apply(norm_q(q).reshape(shape), grid, d),
        rope.rope_apply(norm_k(k).reshape(shape), grid, d),
    )


class TestQKNormRoPE(unittest.TestCase):
    def setUp(self):
        mx.random.seed(42)

    def assert_outputs(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for a, b in zip(actual, expected):
            self.assertEqual(a.shape, b.shape)
            self.assertEqual(a.dtype, b.dtype)
            self.assertTrue(mx.allclose(a, b, atol=1e-5, rtol=1e-5).item())

    def check_case(self, dim, grid, dtype, weight_dtype, d=128, strided=False):
        length = math.prod(grid)
        grid = [grid, grid]
        x = mx.random.normal((2, length, 3 * dim * (2 if strided else 1)), dtype=dtype)
        if strided:
            x = x[..., ::2]
        q, k = (nn.RMSNorm(dim, eps=1e-4) for _ in range(2))
        for norm in (q, k):
            norm.weight = mx.random.normal((dim,), dtype=weight_dtype)

        def apply(x):
            return rope.qk_norm_rope(x, q, k, grid, d)

        expected = reference(x, q, k, grid, d)
        self.assert_outputs(apply(x), expected)
        self.assert_outputs(mx.compile(apply)(x), expected)

    def test_wan_widths(self):
        for dim in (1536, 5120):
            for dtype in (mx.float16, mx.bfloat16, mx.float32):
                with self.subTest(dim=dim, dtype=dtype):
                    self.check_case(dim, [2, 3, 5], dtype, dtype)
            self.check_case(dim, [1, 1, 7], mx.float32, mx.bfloat16, strided=True)
            self.check_case(dim, [1, 1, 1], mx.float16, mx.float32)

    def test_fallback(self):
        with patch.object(rope, "_get_norm_rope_kernel") as kernel:
            self.check_case(256, [2, 3, 1], mx.float32, mx.float32, d=64)
            with mx.stream(mx.cpu):
                self.check_case(1536, [1, 2, 3], mx.float32, mx.float32)
            kernel.assert_not_called()

    def test_transforms(self):
        dim, grid = 1536, [[1, 2, 3]]
        x = mx.random.normal((1, 6, 3 * dim))
        q, k = nn.RMSNorm(dim), nn.RMSNorm(dim)

        def check(op):
            def apply(x):
                return op(x, q, k, grid, 128)

            _, vjp = mx.vjp(apply, [x], [mx.ones_like(y) for y in apply(x)])
            _, jvp = mx.jvp(apply, [x], [x])
            mapped = mx.vmap(apply)(mx.stack([x, -x]))
            return (*vjp, *jvp, *mapped)

        self.assert_outputs(check(rope.qk_norm_rope), check(reference))

    @unittest.skipUnless(rope._can_fuse, "needs Metal and MLX >= 0.32.5")
    def test_compiled_attention(self):
        layer = WanSelfAttention(1536, 12)
        layer.set_dtype(mx.bfloat16)
        x, grid = mx.random.normal((1, 30, 1536)), [[2, 3, 5]]
        qkv = layer.qkv(x)
        q, k = reference(qkv, layer.norm_q, layer.norm_k, grid, 128)
        v = mx.split(qkv, 3, -1)[2].reshape(q.shape)
        y = mx.fast.scaled_dot_product_attention(
            *(t.transpose(0, 2, 1, 3) for t in (q, k, v)), scale=128**-0.5
        )
        expected = layer.o(y.transpose(0, 2, 1, 3).reshape(x.shape))
        with patch.object(
            rope, "_get_norm_rope_kernel", wraps=rope._get_norm_rope_kernel
        ) as kernel:
            actual = mx.compile(layer.__call__, inputs=[layer.state])(x, grid)
            self.assert_outputs([actual], [expected])
            kernel.assert_called_once()


if __name__ == "__main__":
    unittest.main()
