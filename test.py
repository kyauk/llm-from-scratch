"""Run with python -m unittest -v test."""

import unittest

import torch
import torch.nn.functional as F
from torch.testing import assert_close

from config import TransformerConfig
from model import (
    FFN,
    RMSNorm,
    SelfAttention,
    TransformerBlock,
    TransformerLM,
    apply_rope,
    precompute_rope_freqs,
)


class TransformerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        # Keep the same grouped attention structure with a small CPU workload.
        self.cfg = TransformerConfig(
            vocab_size=64, max_seq_len=12, d_model=32, n_heads=8,
            n_kv_heads=2, d_ff=80, n_layers=2,
        )
        self.x = torch.randn(2, 7, self.cfg.d_model)
        self.head_dim = self.cfg.d_model // self.cfg.n_heads
        self.cos, self.sin = precompute_rope_freqs(self.head_dim, self.x.size(1))

    def test_rmsnorm_matches_pytorch(self):
        norm = RMSNorm(self.cfg.d_model, self.cfg)
        with torch.no_grad():
            norm.weight.uniform_(0.5, 1.5)
        self.x[0, 0].zero_()
        expected = F.rms_norm(self.x, (self.cfg.d_model,), norm.weight, self.cfg.eps)
        assert_close(norm(self.x), expected)

    def test_rope_rotates_adjacent_pairs(self):
        # With four coordinates and base 100, the angles at position 1 are 1 and 0.1.
        cos, sin = precompute_rope_freqs(4, 2, base=100.0)
        x = torch.tensor([1., 2., 3., 4.]).expand(1, 1, 2, 4)
        rotated = apply_rope(x, cos, sin)
        assert_close(rotated[..., 0, :], x[..., 0, :])
        angles = torch.tensor([1., 0.1])
        pairs = torch.tensor([1 + 2j, 3 + 4j])
        expected = torch.view_as_real(pairs * torch.exp(1j * angles)).flatten()
        assert_close(rotated[0, 0, 1], expected)

    def test_gqa_matches_pytorch_attention(self):
        attn = SelfAttention(self.cfg)

        def split_heads(projection):
            return projection(self.x).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        q = apply_rope(split_heads(attn.W_Q), self.cos, self.sin)
        k = apply_rope(split_heads(attn.W_K), self.cos, self.sin)
        v = split_heads(attn.W_V)
        # Explicitly copy KV heads to check the model's grouped broadcasting.
        copies = self.cfg.n_heads // self.cfg.n_kv_heads
        reference = F.scaled_dot_product_attention(
            q, k.repeat_interleave(copies, dim=1), v.repeat_interleave(copies, dim=1),
            is_causal=True,
        )
        expected = attn.W_O(reference.transpose(1, 2).flatten(2))
        assert_close(attn(self.x, self.cos, self.sin), expected)

    def test_swiglu(self):
        ffn = FFN(self.cfg)
        up = ffn.W_up(self.x)
        expected = ffn.W_down(up * torch.sigmoid(up) * ffn.W_gate(self.x))
        assert_close(ffn(self.x), expected)

    def test_residuals_preserve_input_when_branches_are_zero(self):
        block = TransformerBlock(self.cfg)
        with torch.no_grad():
            block.attention.W_O.weight.zero_()
            block.ffn.W_down.weight.zero_()
        assert_close(block(self.x, self.cos, self.sin), self.x)

    def test_logits_for_different_sequence_lengths(self):
        model = TransformerLM(self.cfg).eval()
        for length in (1, 7, self.cfg.max_seq_len):
            with self.subTest(length=length):
                tokens = torch.randint(self.cfg.vocab_size, (2, length))
                logits = model(tokens)
                self.assertEqual(logits.shape, (2, length, self.cfg.vocab_size))
                self.assertTrue(torch.isfinite(logits).all())

    def test_future_tokens_cannot_change_prefix_logits(self):
        model = TransformerLM(self.cfg).eval()
        tokens = torch.randint(self.cfg.vocab_size, (2, 9))
        assert_close(model(tokens)[:, :4], model(tokens[:, :4]))

    def test_embedding_weight_sharing(self):
        for tied in (False, True):
            with self.subTest(tied=tied):
                self.cfg.tie_embedding = tied
                model = TransformerLM(self.cfg)
                self.assertEqual(model.token_embedding.weight is model.LMHead.weight, tied)

    def test_next_token_loss_backpropagates(self):
        model = TransformerLM(self.cfg)
        tokens = torch.randint(self.cfg.vocab_size, (2, 8))
        logits = model(tokens[:, :-1])
        loss = F.cross_entropy(logits.transpose(1, 2), tokens[:, 1:])
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, param in model.named_parameters():
            with self.subTest(parameter=name):
                grad = param.grad
                if grad is None:
                    self.fail(f"No gradient for {name}")
                self.assertTrue(torch.isfinite(grad).all())
                self.assertTrue(grad.any())


if __name__ == "__main__":
    unittest.main()
