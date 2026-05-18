"""
Unit tests for the refactored BPE tokenizer.

Covers:
- Encoder: pure list-based encode/decode, batch operations
- BPETokenizer: __call__ single-only, encode_batch tensor output,
  attention_mask, lengths, required pad_token_id
"""

import unittest
import torch
from mingpt.bpe import Encoder, BPETokenizer, get_encoder


class TestEncoder(unittest.TestCase):
    """Test the pure Python Encoder layer (no tensor dependencies)."""

    @classmethod
    def setUpClass(cls):
        cls.encoder: Encoder = get_encoder()

    def test_encode_returns_list(self):
        ids = self.encoder.encode('Hello world')
        self.assertIsInstance(ids, list)
        self.assertEqual(len(ids), 2)
        self.assertEqual(ids, [15496, 995])

    def test_decode_returns_string(self):
        text = self.encoder.decode([15496, 995])
        self.assertIsInstance(text, str)
        self.assertEqual(text, 'Hello world')

    def test_encode_roundtrip(self):
        original = "Hello!!!!!!!!!? 🤗, my dog is a little"
        ids = self.encoder.encode(original)
        decoded = self.encoder.decode(ids)
        self.assertEqual(decoded, original)

    def test_encode_batch_returns_list_of_lists(self):
        texts = ['Hello world', 'Goodbye', '']
        result = self.encoder.encode_batch(texts)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 3)
        self.assertIsInstance(result[0], list)
        self.assertIsInstance(result[1], list)
        self.assertIsInstance(result[2], list)
        self.assertEqual(result[0], [15496, 995])
        self.assertEqual(result[1], [10248, 16390])
        self.assertEqual(result[2], [])

    def test_decode_batch_returns_list_of_strings(self):
        batch_ids = [[15496, 995], [10248, 16390], []]
        result = self.encoder.decode_batch(batch_ids)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0], 'Hello world')
        self.assertEqual(result[1], 'Goodbye')
        self.assertEqual(result[2], '')

    def test_encode_batch_roundtrip(self):
        texts = ['Hello world', 'Goodbye', 'Testing 123']
        ids = self.encoder.encode_batch(texts)
        decoded = self.encoder.decode_batch(ids)
        self.assertEqual(decoded, texts)


class TestBPETokenizer(unittest.TestCase):
    """Test the PyTorch-aware BPETokenizer wrapper."""

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = BPETokenizer()
        cls.encoder = get_encoder()
        cls.eos_id = cls.encoder.encoder['<|endoftext|>']

    def test_call_accepts_single_string(self):
        result = self.tokenizer('Hello world')
        self.assertIsInstance(result, torch.Tensor)
        self.assertEqual(result.dtype, torch.long)
        self.assertEqual(result.ndim, 2)
        self.assertEqual(result.shape, (1, 2))
        self.assertEqual(result.tolist(), [[15496, 995]])

    def test_call_rejects_list_input(self):
        with self.assertRaises(AssertionError):
            self.tokenizer(['Hello world', 'Goodbye'])

    def test_decode_1d_tensor(self):
        ids = torch.tensor([15496, 995], dtype=torch.long)
        result = self.tokenizer.decode(ids)
        self.assertIsInstance(result, str)
        self.assertEqual(result, 'Hello world')

    def test_decode_2d_tensor(self):
        ids = torch.tensor([[15496, 995], [10248, 16390]], dtype=torch.long)
        result = self.tokenizer.decode(ids)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 2)
        self.assertEqual(result, ['Hello world', 'Goodbye'])

    def test_encode_batch_basic(self):
        texts = ['Hello world', 'Goodbye']
        result = self.tokenizer.encode_batch(texts, pad_token_id=self.eos_id)
        self.assertIsInstance(result, torch.Tensor)
        self.assertEqual(result.dtype, torch.long)
        self.assertEqual(result.ndim, 2)
        self.assertEqual(result.shape, (2, 2))

    def test_encode_batch_requires_pad_token_id(self):
        with self.assertRaises(TypeError):
            self.tokenizer.encode_batch(['Hello', 'World'])

    def test_encode_batch_with_attention_mask(self):
        texts = ['Hello world! This is longer.', 'Hi']
        input_ids, mask = self.tokenizer.encode_batch(
            texts,
            pad_token_id=self.eos_id,
            return_attention_mask=True
        )
        self.assertIsInstance(input_ids, torch.Tensor)
        self.assertIsInstance(mask, torch.Tensor)
        self.assertEqual(input_ids.shape, mask.shape)
        self.assertEqual(mask.dtype, torch.long)
        self.assertEqual(mask[0].tolist(), [1] * mask.shape[1])
        self.assertEqual(mask[1, 0].item(), 1)
        self.assertTrue(all(v == 0 for v in mask[1, 1:].tolist()))

    def test_encode_batch_with_lengths(self):
        texts = ['Hello world! This is longer.', 'Hi']
        input_ids, lengths = self.tokenizer.encode_batch(
            texts,
            pad_token_id=self.eos_id,
            return_lengths=True
        )
        self.assertIsInstance(lengths, torch.Tensor)
        self.assertEqual(lengths.dtype, torch.long)
        self.assertEqual(lengths.shape, (2,))
        self.assertEqual(lengths[0].item(), len(self.encoder.encode(texts[0])))
        self.assertEqual(lengths[1].item(), len(self.encoder.encode(texts[1])))

    def test_encode_batch_full_output(self):
        texts = ['Hello world! This is longer.', 'Hi', 'Third']
        result = self.tokenizer.encode_batch(
            texts,
            pad_token_id=self.eos_id,
            return_attention_mask=True,
            return_lengths=True
        )
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 3)
        input_ids, mask, lengths = result
        self.assertEqual(input_ids.shape[0], 3)
        self.assertEqual(mask.shape[0], 3)
        self.assertEqual(lengths.shape[0], 3)
        self.assertEqual(input_ids.shape[1], mask.shape[1])
        self.assertEqual(lengths.tolist(), [
            len(self.encoder.encode(t)) for t in texts
        ])

    def test_encode_batch_padding_uses_provided_id(self):
        custom_pad = 12345
        texts = ['Hello', 'World! This is longer text.']
        input_ids = self.tokenizer.encode_batch(texts, pad_token_id=custom_pad)
        first_len = len(self.encoder.encode(texts[0]))
        self.assertTrue(
            all(v == custom_pad for v in input_ids[0, first_len:].tolist())
        )

    def test_encode_batch_decode_roundtrip(self):
        texts = ['Hello world! This is a longer sentence.', 'Hi there', '']
        result = self.tokenizer.encode_batch(
            texts,
            pad_token_id=self.eos_id,
            return_lengths=True
        )
        input_ids, lengths = result

        decoded = self.tokenizer.decode(input_ids)
        self.assertIsInstance(decoded, list)
        self.assertEqual(len(decoded), len(texts))

        for orig, dec, length in zip(texts, decoded, lengths):
            dec_stripped = dec.replace('<|endoftext|>', '')
            self.assertEqual(dec_stripped, orig)


if __name__ == '__main__':
    unittest.main()
