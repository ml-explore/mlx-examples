import unittest

import mlx.core as mx

from segment_anything import image_encoder, transformer


def reference_attention(q, k, v, scale, bias=None):
    scores = (q * scale) @ k.swapaxes(-1, -2)
    if bias is not None:
        scores = scores + bias
    return mx.softmax(scores, axis=-1) @ v


def reference_rel_pos_bias(q, rel_pos_h, rel_pos_w, size):
    h, w = size
    Rh = image_encoder.get_rel_pos(h, h, rel_pos_h)
    Rw = image_encoder.get_rel_pos(w, w, rel_pos_w)
    B, n_heads, _, dim = q.shape
    r_q = q.reshape(B, n_heads, h, w, dim)
    bias = mx.zeros((B, n_heads, h, w, h, w))
    for i in range(h):
        for j in range(w):
            rel_h = r_q[:, :, i, j] @ Rh[i].T
            rel_w = r_q[:, :, i, j] @ Rw[j].T
            bias[:, :, i, j] = rel_h[..., :, None] + rel_w[..., None, :]
    return bias.reshape(B, n_heads, h * w, h * w)


class TestAttention(unittest.TestCase):
    def setUp(self):
        mx.random.seed(0)

    def test_image_encoder_attention(self):
        B, H, W, dim, n_heads = 2, 6, 5, 64, 4
        attn = image_encoder.Attention(
            dim, num_heads=n_heads, use_rel_pos=True, input_size=(H, W)
        )
        attn.rel_pos_h = mx.random.normal(attn.rel_pos_h.shape)
        attn.rel_pos_w = mx.random.normal(attn.rel_pos_w.shape)
        x = mx.random.normal((B, H, W, dim))

        qkv = attn.qkv(x).reshape(B, H * W, 3, n_heads, -1).transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        bias = reference_rel_pos_bias(q, attn.rel_pos_h, attn.rel_pos_w, (H, W))
        expected = reference_attention(q, k, v, attn.scale, bias)
        expected = expected.reshape(B, n_heads, H, W, -1).transpose(0, 2, 3, 1, 4)
        expected = attn.proj(expected.reshape(B, H, W, dim))

        self.assertTrue(mx.allclose(attn(x), expected, atol=1e-4, rtol=1e-4))

    def test_two_way_transformer_attention(self):
        B, n_q, n_k, dim, n_heads = 2, 7, 64, 256, 8
        attn = transformer.Attention(dim, n_heads, downsample_rate=2)
        q_in = mx.random.normal((B, n_q, dim))
        k_in = mx.random.normal((B, n_k, dim))
        v_in = mx.random.normal((B, n_k, dim))

        def heads(x):
            return x.reshape(B, -1, n_heads, dim // 2 // n_heads).transpose(0, 2, 1, 3)

        q = heads(attn.q_proj(q_in))
        k = heads(attn.k_proj(k_in))
        v = heads(attn.v_proj(v_in))
        expected = reference_attention(q, k, v, q.shape[-1] ** -0.5)
        expected = attn.out_proj(expected.transpose(0, 2, 1, 3).reshape(B, n_q, -1))

        self.assertTrue(
            mx.allclose(attn(q_in, k_in, v_in), expected, atol=1e-4, rtol=1e-4)
        )


if __name__ == "__main__":
    unittest.main()
