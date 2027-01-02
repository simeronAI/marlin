"""CPU unit tests for the standalone Marlin reference primitives."""
import unittest
import torch
import torch.nn as nn

from marlin import (
    DifferentiableLoopCache,
    find_subspan_token_indices,
    inject_virtual_prefix,
    make_causal_4d_mask,
    overwrite_register_slots,
    soft_decode_slots,
    soft_decode_topk,
    soft_decode_topk_module,
)


class ScaledHead(nn.Module):
    """Minimal replica of an untied nGPT LM head with learned per-vocab logit scaling."""

    def __init__(self, vocab: int, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(vocab, dim) * 0.1)
        self.scale = nn.Parameter(torch.ones(vocab) * 2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.weight.t()) * self.scale


class FakeQuantizedHead(nn.Module):
    """Simulates a quantized linear head whose .weight tensor is int8."""

    def __init__(self, vocab: int, dim: int) -> None:
        super().__init__()
        self.register_buffer("weight", torch.ones(vocab, dim, dtype=torch.int8))
        self.proj = nn.Linear(dim, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class FakeFastBPETokenizer:
    """Simulates a GPT-2/Qwen/Ouro/Dory leading-space BPE tokenizer with offset_mapping."""

    def __call__(self, text: str, return_offsets_mapping: bool = False, add_special_tokens: bool = False):
        # Tokenize into leading-space words (merging space with following word, like byte-level BPE)
        offsets = []
        i = 0
        n = len(text)
        while i < n:
            start = i
            if text[i] == " ":
                i += 1
            while i < n and text[i] not in " \n?":
                i += 1
            if i == start:
                i += 1
            # Split long names like "Angles" into two subtokens (" Ang", "les")
            tok = text[start:i]
            if tok.strip() == "Angles":
                mid = start + (4 if tok.startswith(" ") else 3)
                offsets.append((start, mid))
                offsets.append((mid, i))
            else:
                offsets.append((start, i))
        return {"input_ids": list(range(len(offsets))), "offset_mapping": offsets}


class TestMarlinOps(unittest.TestCase):
    def test_soft_decode_topk_rms_and_gradients(self) -> None:
        torch.manual_seed(0)
        V, D = 256, 32
        embed = nn.Parameter(torch.randn(V, D) * 0.25)
        lm_head = nn.Parameter(torch.randn(V, D) * 0.25)
        h = torch.randn(2, 4, D, requires_grad=True)

        z, logits = soft_decode_topk(h, lm_head, embed, k=32, tau=1.0, match_embed_rms=True)
        self.assertEqual(z.shape, (2, 4, D))
        self.assertEqual(logits.shape, (2, 4, V))
        self.assertEqual(logits.dtype, torch.float32)

        ref_rms = embed.detach().float().pow(2).mean(dim=-1).sqrt().mean()
        z_rms = z.detach().float().pow(2).mean(dim=-1).sqrt()
        self.assertTrue(torch.allclose(z_rms, ref_rms.expand_as(z_rms), atol=1e-4))

        z.pow(2).sum().backward()
        self.assertIsNotNone(h.grad)
        self.assertGreater(h.grad.abs().sum().item(), 0.0)
        self.assertGreater(lm_head.grad.abs().sum().item(), 0.0)
        self.assertGreater(embed.grad.abs().sum().item(), 0.0)

    def test_slot_chunks_match_dense_projection_and_gradients(self) -> None:
        torch.manual_seed(17)
        h = torch.randn(3, 2, 8, requires_grad=True).transpose(0, 1)
        embed = torch.randn(23, 8, requires_grad=True)
        head = ScaledHead(23, 8)
        for proj, dense in [(embed, soft_decode_topk), (head, soft_decode_topk_module)]:
            with self.subTest(head=type(proj)):
                expected, _ = dense(h, proj, embed, k=5, tau=0.7)
                slots = soft_decode_slots(h, proj, embed, k=5, tau=0.7, chunk_size=4)
                torch.testing.assert_close(slots, expected)
                inputs = [h, embed]
                if proj is head:
                    inputs.extend(head.parameters())
                grad = torch.randn_like(slots)
                left = torch.autograd.grad(slots, inputs, grad)
                right = torch.autograd.grad(expected, inputs, grad)
                for a, b in zip(left, right):
                    torch.testing.assert_close(a, b)

    def test_slot_chunks_bound_head_batch_size(self) -> None:
        h = torch.randn(7, 8)
        embed = torch.randn(19, 8)
        head = nn.Linear(8, 19)
        expected, _ = soft_decode_topk_module(h, head, embed, match_embed_rms=False)
        sizes = []
        with head.register_forward_pre_hook(lambda _, args: sizes.append(args[0].size(0))):
            slots = soft_decode_slots(h, head, embed, match_embed_rms=False, chunk_size=3)
        self.assertEqual(sizes, [3, 3, 1])
        torch.testing.assert_close(slots, expected)
        with self.assertRaises(ValueError):
            soft_decode_slots(h, head, embed, chunk_size=0)

    def test_zero_vector_grad_no_nan_and_fp16_low_tau(self) -> None:
        V, D = 64, 16
        embed = nn.Parameter(torch.zeros(V, D))
        lm_head = nn.Parameter(torch.randn(V, D) * 5.0)
        h = torch.randn(2, D, requires_grad=True)

        z, _ = soft_decode_topk(h, lm_head, embed, k=16, tau=1.0, match_embed_rms=True)
        z.sum().backward()
        self.assertFalse(torch.isnan(z).any())
        self.assertFalse(torch.isnan(h.grad).any())

        # FP16 with small tau must not overflow top_vals / tau before upcasting to FP32
        embed_fp16 = torch.randn(V, D, dtype=torch.float16) * 0.2
        head_fp16 = torch.randn(V, D, dtype=torch.float16) * 10.0
        h_fp16 = torch.randn(2, D, dtype=torch.float16) * 5.0
        z16, logits16 = soft_decode_topk(h_fp16, head_fp16, embed_fp16, k=16, tau=1e-4)
        self.assertFalse(torch.isnan(z16).any())
        self.assertFalse(torch.isinf(z16).any())
        self.assertEqual(logits16.dtype, torch.float32)

        with self.assertRaises(ValueError):
            soft_decode_topk(h, lm_head, embed, k=0)
        with self.assertRaises(ValueError):
            soft_decode_topk(h, lm_head, embed, tau=0.0)

    def test_soft_decode_topk_module_custom_and_quantized_head(self) -> None:
        torch.manual_seed(1)
        V, D = 128, 16
        embed = nn.Parameter(torch.randn(V, D) * 0.3)
        head = ScaledHead(V, D)
        h = torch.randn(3, D, requires_grad=True)

        z, logits = soft_decode_topk_module(h, head, embed, k=16, tau=1.0, match_embed_rms=True)
        self.assertEqual(z.shape, (3, D))
        self.assertEqual(logits.shape, (3, V))
        z.sum().backward()
        self.assertGreater(head.scale.grad.abs().sum().item(), 0.0)

        # Quantized int8 weight attribute must not truncate float hidden states to int8
        qhead = FakeQuantizedHead(V, D)
        zq, _ = soft_decode_topk_module(h.detach(), qhead, embed.detach(), k=16)
        self.assertEqual(zq.dtype, h.dtype)
        self.assertFalse(torch.isnan(zq).any())

        # Composite wrapper module (no direct .weight attribute) resolves parameter dtype cleanly
        seq_head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, V, bias=False)).to(dtype=torch.bfloat16)
        z_seq, logits_seq = soft_decode_topk_module(h.detach().float(), seq_head, embed.detach().bfloat16(), k=16)
        self.assertEqual(z_seq.shape, (3, D))
        self.assertEqual(z_seq.dtype, torch.float32)
        self.assertEqual(logits_seq.dtype, torch.float32)
        self.assertFalse(torch.isnan(z_seq).any())

        # Plain callable lm_head (not an nn.Module) still works without AttributeError
        w = embed.detach()
        z_fn, logits_fn = soft_decode_topk_module(h.detach(), lambda x: x @ w.t(), w, k=16)
        self.assertEqual(z_fn.shape, (3, D))
        self.assertEqual(logits_fn.shape, (3, V))

    def test_inject_virtual_prefix_right_left_and_all_pad(self) -> None:
        B, T, M, D = 3, 5, 2, 8
        prompt = torch.arange(B * T * D, dtype=torch.float32).reshape(B, T, D)
        slots = torch.full((B, M, D), -1.0)

        # Right-padded including an all-pad row
        mask_right = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]])
        comb, new_mask = inject_virtual_prefix(prompt, slots, mask_right, bos_count=1, padding_side="right")
        self.assertEqual(comb.shape, (B, T + M, D))
        self.assertTrue(torch.equal(comb[0, 0], prompt[0, 0]))
        self.assertTrue(torch.equal(comb[0, 1 : 1 + M], slots[0]))
        self.assertEqual(new_mask[0].tolist(), [1, 1, 1, 1, 1, 1, 0])
        self.assertEqual(new_mask[2].tolist(), [0, 0, 0, 0, 0, 0, 0])

        # Left-padded including an interior 0 and an all-pad row
        mask_left = torch.tensor([[0, 0, 1, 1, 1], [0, 1, 0, 1, 1], [0, 0, 0, 0, 0]])
        comb_l, new_mask_l = inject_virtual_prefix(prompt, slots, mask_left, bos_count=1, padding_side="left")
        self.assertEqual(new_mask_l[0].tolist(), [0, 0, 1, 1, 1, 1, 1])
        self.assertEqual(new_mask_l[1].tolist(), [0, 1, 1, 1, 0, 1, 1])
        self.assertEqual(new_mask_l[2].tolist(), [0, 0, 0, 0, 0, 0, 0])
        self.assertTrue(torch.equal(comb_l[0, 2], prompt[0, 2]))
        self.assertTrue(torch.equal(comb_l[0, 3 : 3 + M], slots[0]))
        self.assertTrue(torch.equal(comb_l[0, 3 + M :], prompt[0, 3:]))

        with self.assertRaises(ValueError):
            inject_virtual_prefix(prompt, slots, padding_side="center")

    def test_overwrite_register_right_left_and_validation(self) -> None:
        B, T, M, D = 2, 6, 1, 8
        prompt = torch.randn(B, T, D)
        slot_h1 = torch.ones(B, M, D)
        slot_h2 = torch.full((B, M, D), 2.0)

        # Right-padded 100-hop overwrite
        seq, _ = inject_virtual_prefix(prompt, slot_h1)
        for _ in range(100):
            seq = overwrite_register_slots(seq, slot_h2, n_prev_slots=M)
        self.assertEqual(seq.shape, (B, T + M, D))
        self.assertTrue(torch.equal(seq[:, 1 : 1 + M], slot_h2))
        self.assertTrue(torch.equal(seq[:, 0], prompt[:, 0]))
        self.assertTrue(torch.equal(seq[:, 1 + M :], prompt[:, 1:]))

        # Left-padded overwrite must update the slot after left-pad + BOS
        mask_l = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
        seq_l, new_mask_l = inject_virtual_prefix(prompt, slot_h1, mask_l, padding_side="left")
        seq_l2 = overwrite_register_slots(
            seq_l, slot_h2, n_prev_slots=M, attention_mask=new_mask_l, padding_side="left"
        )
        self.assertTrue(torch.equal(seq_l2[0, 3 : 3 + M], slot_h2[0]))
        self.assertTrue(torch.equal(seq_l2[0, 2], prompt[0, 2]))
        self.assertTrue(torch.equal(seq_l2[1, 1 : 1 + M], slot_h2[1]))

        with self.assertRaises(ValueError):
            overwrite_register_slots(seq, torch.ones(B, 2, D), n_prev_slots=1)

        # Left-padded row where first_valid + bos_count + n_prev_slots > T must raise rather than silently truncate
        short_mask_l = torch.tensor([[0, 0, 0, 0, 1, 1], [1, 1, 1, 1, 1, 1]])
        with self.assertRaises(ValueError):
            overwrite_register_slots(
                prompt,
                torch.ones(B, 2, D),
                n_prev_slots=2,
                bos_count=1,
                attention_mask=short_mask_l,
                padding_side="left",
            )

    def test_find_subspan_bpe_leading_space_single_and_multi_token(self) -> None:
        tok = FakeFastBPETokenizer()
        p1 = "What's the birth city of the person Ju is married to?\nDirect answer:"
        span1 = find_subspan_token_indices(tok, p1, "Ju", has_bos=True)
        self.assertIsNotNone(span1)
        self.assertEqual(span1[1] - span1[0], 1)

        p2 = "What's the birth city of the person Angles is married to?\nDirect answer:"
        span2 = find_subspan_token_indices(tok, p2, "Angles", has_bos=True)
        self.assertIsNotNone(span2)
        self.assertEqual(span2[1] - span2[0], 2)

    def test_find_subspan_unicode_combining_marks(self) -> None:
        class CharTokenizer:
            def __call__(self, text: str, return_offsets_mapping: bool = False, add_special_tokens: bool = False):
                return {"input_ids": list(range(len(text))), "offset_mapping": [(i, i + 1) for i in range(len(text))]}

        tok = CharTokenizer()
        # Arabic diacritized prompt matched by undiacritized entity query
        ar_prompt = "أين يعيش زوج مُحَمَّد في المدينة؟"
        span = find_subspan_token_indices(tok, ar_prompt, "محمد", has_bos=False)
        self.assertIsNotNone(span)
        self.assertEqual(ar_prompt[span[0] : span[1]], "مُحَمَّد")

        # Combining mark (Shadda) must not act as a word boundary for a partial prefix
        ar_mid = "زرت المدينة المنوّرة أمس"
        self.assertIsNone(find_subspan_token_indices(tok, ar_mid, "المنو", has_bos=False))

        # Raw substring fallback continues past a combining-mark partial hit to find a valid later match
        ar_later = "زرت المدينة المنوّرة والمنو"
        span_later = find_subspan_token_indices(tok, ar_later, "المنو", has_bos=False)
        self.assertIsNotNone(span_later)
        self.assertEqual(ar_later[span_later[0] : span_later[1]], "المنو")

    def test_find_subspan_lowercase_expansion_raw_fallback(self) -> None:
        class CharTokenizer:
            def __call__(self, text: str, return_offsets_mapping: bool = False, add_special_tokens: bool = False):
                return {"input_ids": list(range(len(text))), "offset_mapping": [(i, i + 1) for i in range(len(text))]}

        tok = CharTokenizer()
        # U+0130 lowercases to two code points, so the raw fallback hit for an
        # embedded match sits one index later in the lowercased prompt than in
        # the original; the span must still name the original characters.
        prompt = "\u0130xJu"
        span = find_subspan_token_indices(tok, prompt, "Ju", has_bos=False)
        self.assertEqual(span, (2, 4))
        self.assertEqual(prompt[span[0] : span[1]], "Ju")

        # A query spelled with the expanded lowercase form maps back onto the
        # single original character plus the following one, no further.
        prompt2 = "\u0130stanbul"
        span2 = find_subspan_token_indices(tok, prompt2, "i\u0307s", has_bos=False)
        self.assertEqual(span2, (0, 2))
        self.assertEqual(prompt2[span2[0] : span2[1]], "\u0130s")

        # Ordinary embedded matches are unchanged.
        self.assertEqual(find_subspan_token_indices(tok, "xJu", "Ju", has_bos=False), (1, 3))

        # Greek final sigma: per-character lower() would fold the prompt's
        # last sigma differently from the query's, so the embedded match
        # must be found through casefold on both sides.
        greek_prompt = "x\u039a\u03a9\u03a3\u03a4\u0391\u03a3"
        greek_span = find_subspan_token_indices(tok, greek_prompt, "\u03a4\u0391\u03a3", has_bos=False)
        self.assertEqual(greek_span, (4, 7))
        self.assertEqual(greek_prompt[greek_span[0] : greek_span[1]], "\u03a4\u0391\u03a3")

        # A match may not start or end halfway through an expanded
        # character: the "i" half of U+0130 is skipped for the real "i".
        half_prompt = "\u0130xi"
        self.assertEqual(find_subspan_token_indices(tok, half_prompt, "i", has_bos=False), (2, 3))

    def test_causal_mask_protect_self_with_query_len(self) -> None:
        mask_2d = torch.ones((1, 4), dtype=torch.long)
        bias = torch.tensor([[0.0, 0.0, -1e4, -1e4]])

        # Full prefill keeps the diagonal free of key bias.
        m_full = make_causal_4d_mask(mask_2d, dtype=torch.float32, extra_key_bias=bias)
        self.assertEqual(m_full[0, 0, 3, 3].item(), 0.0)
        self.assertLess(m_full[0, 0, 3, 2].item(), -1e3)

        # Single-token decode: query row 0 is key position K - 1.
        m_dec = make_causal_4d_mask(mask_2d, dtype=torch.float32, extra_key_bias=bias, query_len=1)
        self.assertEqual(m_dec[0, 0, 0, 3].item(), 0.0)
        self.assertLess(m_dec[0, 0, 0, 2].item(), -1e3)

        # Chunked prefill: query i maps to key (K - Q) + i.
        m_chunk = make_causal_4d_mask(mask_2d, dtype=torch.float32, extra_key_bias=bias, query_len=2)
        self.assertEqual(m_chunk[0, 0, 0, 2].item(), 0.0)
        self.assertEqual(m_chunk[0, 0, 1, 3].item(), 0.0)
        self.assertLess(m_chunk[0, 0, 0, 3].item(), -1e6)
        self.assertLess(m_chunk[0, 0, 1, 2].item(), -1e3)

        # protect_self=False keeps the bias on the diagonal.
        m_unprotected = make_causal_4d_mask(
            mask_2d, dtype=torch.float32, extra_key_bias=bias, protect_self=False, query_len=1
        )
        self.assertLess(m_unprotected[0, 0, 0, 3].item(), -1e3)

    def test_causal_mask_chunked_and_multiloop_cache(self) -> None:
        mask_2d = torch.tensor([[1, 1, 1, 0]])
        m4d = make_causal_4d_mask(mask_2d, dtype=torch.float32)
        self.assertEqual(m4d.shape, (1, 1, 4, 4))
        self.assertLess(m4d[0, 0, 0, 1].item(), -1e6)
        self.assertEqual(m4d[0, 0, 2, 0].item(), 0.0)
        self.assertLess(m4d[0, 0, 2, 3].item(), -1e6)

        # Chunked prefill 1 < Q < K must enforce right-aligned causality
        m_chunk = make_causal_4d_mask(torch.ones((1, 5), dtype=torch.long), dtype=torch.float32, query_len=2)
        self.assertEqual(m_chunk.shape, (1, 1, 2, 5))
        self.assertEqual(m_chunk[0, 0, 0, 3].item(), 0.0)
        self.assertLess(m_chunk[0, 0, 0, 4].item(), -1e6)
        self.assertEqual(m_chunk[0, 0, 1, 4].item(), 0.0)

        # Multi-loop cache isolates loop_idx=0 vs loop_idx=1 for the same layer_idx
        cache = DifferentiableLoopCache()
        k0 = torch.randn(1, 2, 3, 4, requires_grad=True)
        v0 = torch.randn(1, 2, 3, 4, requires_grad=True)
        k1 = torch.randn(1, 2, 3, 4, requires_grad=True)
        v1 = torch.randn(1, 2, 3, 4, requires_grad=True)
        cache.update(k0, v0, layer_idx=0, loop_idx=0)
        cache.update(k1, v1, layer_idx=0, loop_idx=1)
        self.assertEqual(cache.get_seq_length(layer_idx=0, loop_idx=0), 3)
        self.assertEqual(cache.get_seq_length(layer_idx=0, loop_idx=1), 3)
        cache.crop(2)
        self.assertEqual(cache.get_seq_length(layer_idx=0, loop_idx=0), 2)
        with self.assertRaises(ValueError):
            cache.crop(-1)

    def test_causal_mask_padded_query_self_guard_and_empty_left_pad(self) -> None:
        # Padded query rows during decode (Q=1) and chunked prefill (Q=2) keep self-diagonal at 0.0
        # so softmax never sees an all-masked row.
        mask_2d = torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.long)
        m_dec = make_causal_4d_mask(mask_2d, dtype=torch.float32, query_len=1)
        self.assertEqual(m_dec[0, 0, 0, 3].item(), 0.0)
        self.assertEqual(m_dec[1, 0, 0, 3].item(), 0.0)
        self.assertFalse(torch.isnan(torch.softmax(m_dec, dim=-1)).any())

        m_chunk = make_causal_4d_mask(mask_2d, dtype=torch.float32, query_len=2)
        self.assertEqual(m_chunk[0, 0, 0, 2].item(), 0.0)
        self.assertEqual(m_chunk[0, 0, 1, 3].item(), 0.0)
        self.assertFalse(torch.isnan(torch.softmax(m_chunk, dim=-1)).any())

        with self.assertRaises(ValueError):
            make_causal_4d_mask(mask_2d, dtype=torch.float32, extra_key_bias=torch.zeros(2, 3))

        # T == 0 in left-padded inject_virtual_prefix must not crash on clamp(0, T - 1)
        empty_prompt = torch.zeros((2, 0, 8), dtype=torch.float32)
        slots = torch.ones((2, 2, 8), dtype=torch.float32)
        empty_mask = torch.zeros((2, 0), dtype=torch.long)
        comb, out_mask = inject_virtual_prefix(empty_prompt, slots, empty_mask, bos_count=0, padding_side="left")
        self.assertEqual(comb.shape, (2, 2, 8))
        self.assertEqual(out_mask.shape, (2, 2))
        self.assertEqual(out_mask.sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
