"""
Test batch encoding functionality of BPETokenizer
"""

import unittest
import torch
from mingpt.bpe import BPETokenizer, Encoder, get_encoder


class TestBatchEncode(unittest.TestCase):

    def setUp(self):
        self.encoder: Encoder = get_encoder()
        self.tokenizer = BPETokenizer()
        self.tokenizer_with_pad = BPETokenizer(pad_token_id=0)

    def test_call_single_string(self):
        """Test that __call__ works with single string (backward compatible)"""
        text = "Hello world"
        result = self.tokenizer(text)
        self.assertIsInstance(result, torch.Tensor)
        self.assertEqual(result.ndim, 2)
        self.assertEqual(result.shape[0], 1)

    def test_call_rejects_list(self):
        """Test that __call__ rejects list input"""
        with self.assertRaises(AssertionError):
            self.tokenizer(["Hello", "World"])

    def test_encode_batch_basic(self):
        """Test basic batch encoding with explicit pad_token_id"""
        texts = [
            "Hello world",
            "This is a longer sentence for testing",
            "Short"
        ]
        result = self.tokenizer.encode_batch(texts, pad_token_id=0)
        self.assertIsInstance(result, dict)
        self.assertIn('input_ids', result)
        self.assertIn('attention_mask', result)
        self.assertIn('lengths', result)
        
        self.assertEqual(result['input_ids'].shape[0], 3)
        self.assertEqual(result['attention_mask'].shape, result['input_ids'].shape)
        self.assertEqual(len(result['lengths']), 3)
        
        max_len = result['input_ids'].shape[1]
        for i in range(3):
            self.assertEqual(result['attention_mask'][i].sum().item(), result['lengths'][i].item())
            self.assertTrue(result['lengths'][i] <= max_len)

    def test_encode_batch_constructor_pad_id(self):
        """Test batch encoding using pad_token_id from constructor"""
        texts = ["Hello world", "Short"]
        result = self.tokenizer_with_pad.encode_batch(texts)
        self.assertIn('input_ids', result)
        self.assertIn('attention_mask', result)
        self.assertIn('lengths', result)

    def test_encode_batch_requires_pad_id(self):
        """Test that padding=True requires pad_token_id"""
        texts = ["Hello", "World"]
        with self.assertRaises(ValueError):
            self.tokenizer.encode_batch(texts)

    def test_encode_batch_max_length(self):
        """Test batch encoding with max_length truncation"""
        texts = [
            "Hello world this is a very long sentence that should be truncated",
            "Short text"
        ]
        max_length = 5
        result = self.tokenizer_with_pad.encode_batch(texts, max_length=max_length)
        self.assertEqual(result['input_ids'].shape[1], max_length)
        self.assertTrue(all(length <= max_length for length in result['lengths'].tolist()))

    def test_encode_batch_no_padding_equal_length(self):
        """Test batch encoding without padding with equal length sequences"""
        texts = [
            "Hello world",
            "Hello there"
        ]
        result = self.tokenizer.encode_batch(texts, padding=False)
        self.assertIsInstance(result, dict)
        self.assertIn('input_ids', result)
        self.assertIn('lengths', result)
        self.assertNotIn('attention_mask', result)
        self.assertIsInstance(result['input_ids'], torch.Tensor)
        self.assertEqual(result['input_ids'].ndim, 2)
        self.assertEqual(result['input_ids'].shape[0], 2)
        self.assertEqual(result['lengths'][0], result['lengths'][1])

    def test_encode_batch_no_padding_mismatched_length(self):
        """Test that padding=False raises error for mismatched lengths"""
        texts = [
            "Hello world",
            "Short"
        ]
        with self.assertRaises(ValueError) as context:
            self.tokenizer.encode_batch(texts, padding=False)
        error_msg = str(context.exception)
        self.assertIn("padding=False requires all sequences to have the same length", error_msg)
        self.assertIn("index 1", error_msg)

    def test_encode_batch_roundtrip(self):
        """Test that encoded batches can be decoded correctly (without padding tokens)"""
        texts = [
            "Hello world",
            "Hello there",
            "Hello again"
        ]
        encoded = self.tokenizer.encode_batch(texts, padding=False)
        decoded = [self.tokenizer.decode(ids) for ids in encoded['input_ids']]
        
        for original, dec in zip(texts, decoded):
            self.assertEqual(original, dec)

    def test_encode_batch_roundtrip_with_padding(self):
        """Test that padded batches can be decoded correctly using lengths"""
        texts = [
            "Hello world!",
            "This is a longer test sentence",
            "Short"
        ]
        encoded = self.tokenizer_with_pad.encode_batch(texts)
        # Decode only up to the actual length for each sequence
        decoded = []
        for i in range(len(texts)):
            length = encoded['lengths'][i].item()
            seq = encoded['input_ids'][i][:length]
            decoded.append(self.tokenizer.decode(seq))
        
        for original, dec in zip(texts, decoded):
            self.assertEqual(original, dec)

    def test_encode_batch_with_eos_in_text(self):
        """Test that real <|endoftext|> in text is preserved and not confused with padding"""
        texts = [
            "Hello<|endoftext|>World",
            "Short"
        ]
        encoded = self.tokenizer_with_pad.encode_batch(texts)
        # Decode the full tensor (including padding)
        decoded = self.tokenizer.decode(encoded['input_ids'])
        # The first text should contain <|endoftext|>
        self.assertIn('<|endoftext|>', decoded[0])
        # The second text should have padding tokens appended, which decode to <|endoftext|>
        # But we can verify the lengths are correct
        self.assertEqual(encoded['lengths'][1], len(self.tokenizer.encoder.encode("Short")))

    def test_invalid_input_type(self):
        """Test that invalid input types raise appropriate errors"""
        with self.assertRaises(TypeError):
            self.tokenizer.encode_batch(123)
        
        with self.assertRaises(TypeError):
            self.tokenizer.encode_batch(["valid", 123, "also valid"])

    def test_empty_list(self):
        """Test that empty list raises ValueError"""
        with self.assertRaises(ValueError):
            self.tokenizer.encode_batch([])

    def test_decode_1d_tensor(self):
        """Test decoding a 1D tensor"""
        text = "Hello world"
        encoded = self.tokenizer(text)
        decoded = self.tokenizer.decode(encoded[0])
        self.assertEqual(text, decoded)

    def test_decode_2d_tensor(self):
        """Test decoding a 2D tensor"""
        texts = ["Hello", "World"]
        encoded = self.tokenizer_with_pad.encode_batch(texts)
        decoded = self.tokenizer.decode(encoded['input_ids'])
        self.assertIsInstance(decoded, list)
        self.assertEqual(len(decoded), 2)

    def test_decode_invalid_dimensions(self):
        """Test that decoding invalid dimensions raises error"""
        with self.assertRaises(ValueError):
            self.tokenizer.decode(torch.zeros((2, 2, 2)))

    def test_padding_token_not_eos(self):
        """Test that padding uses the specified pad_token_id, not eos_token_id"""
        texts = ["Hello", "World!"]
        pad_id = 123
        result = self.tokenizer.encode_batch(texts, pad_token_id=pad_id)
        # Check that padding tokens are pad_id, not eos_token_id
        eos_id = self.tokenizer.eos_token_id
        for i, length in enumerate(result['lengths']):
            # After the actual tokens, padding should be pad_id
            padding_part = result['input_ids'][i][length:]
            self.assertTrue((padding_part == pad_id).all())
            # EOS token should not appear unless it's actually in the text
            if i == 0:  # "Hello" doesn't contain <|endoftext|>
                self.assertFalse(eos_id in result['input_ids'][i][:length])

    def test_encoder_and_tokenizer_consistency_with_padding(self):
        """Test that Encoder and BPETokenizer return consistent results with padding"""
        texts = [
            "Hello world",
            "This is a longer sentence",
            "Short"
        ]
        pad_id = 0
        enc_result = self.encoder.encode_batch(texts, padding=True, pad_token_id=pad_id)
        tok_result = self.tokenizer.encode_batch(texts, padding=True, pad_token_id=pad_id)

        self.assertEqual(enc_result.keys(), tok_result.keys())
        self.assertEqual(enc_result['lengths'], tok_result['lengths'].tolist())
        self.assertEqual(enc_result['input_ids'], tok_result['input_ids'].tolist())
        self.assertEqual(enc_result['attention_mask'], tok_result['attention_mask'].tolist())

    def test_encoder_and_tokenizer_consistency_no_padding(self):
        """Test that Encoder and BPETokenizer return consistent results without padding"""
        texts = ["Hello world", "Hello there", "Hello again"]
        enc_result = self.encoder.encode_batch(texts, padding=False)
        tok_result = self.tokenizer.encode_batch(texts, padding=False)

        self.assertEqual(enc_result.keys(), tok_result.keys())
        self.assertNotIn('attention_mask', enc_result)
        self.assertNotIn('attention_mask', tok_result)
        self.assertEqual(enc_result['lengths'], tok_result['lengths'].tolist())
        self.assertEqual(enc_result['input_ids'], tok_result['input_ids'].tolist())

    def test_encoder_and_tokenizer_consistency_truncation(self):
        """Test that Encoder and BPETokenizer return consistent results with truncation"""
        texts = [
            "Hello world this is a very long sentence",
            "Short"
        ]
        max_length = 5
        pad_id = 0
        enc_result = self.encoder.encode_batch(texts, padding=True, max_length=max_length, pad_token_id=pad_id)
        tok_result = self.tokenizer.encode_batch(texts, padding=True, max_length=max_length, pad_token_id=pad_id)

        self.assertEqual(enc_result['lengths'], tok_result['lengths'].tolist())
        self.assertTrue(all(l <= max_length for l in enc_result['lengths']))
        self.assertEqual(enc_result['input_ids'], tok_result['input_ids'].tolist())
        self.assertEqual(enc_result['attention_mask'], tok_result['attention_mask'].tolist())

    def test_encoder_invalid_inputs(self):
        """Test that Encoder.encode_batch rejects invalid inputs same as BPETokenizer"""
        with self.assertRaises(TypeError):
            self.encoder.encode_batch(123)
        with self.assertRaises(TypeError):
            self.encoder.encode_batch(["valid", 123])
        with self.assertRaises(ValueError):
            self.encoder.encode_batch([])
        with self.assertRaises(ValueError):
            self.encoder.encode_batch(["a", "b"], padding=True)  # no pad_token_id

    def test_encoder_lengths_semantics(self):
        """Test that lengths reflect actual length after truncation, attention_mask correctly marks padding"""
        texts = [
            "Hello world this is a long sentence that will be truncated",
            "Short"
        ]
        max_length = 8
        pad_id = 999
        result = self.encoder.encode_batch(texts, padding=True, max_length=max_length, pad_token_id=pad_id)

        self.assertEqual(len(result['input_ids'][0]), max_length)
        self.assertEqual(len(result['attention_mask'][0]), max_length)
        self.assertEqual(result['lengths'][0], max_length)  # truncated
        self.assertEqual(result['lengths'][1], len(self.encoder.encode("Short")))
        self.assertEqual(sum(result['attention_mask'][0]), result['lengths'][0])
        self.assertEqual(sum(result['attention_mask'][1]), result['lengths'][1])
        # Verify padding tokens are correct
        for i, length in enumerate(result['lengths']):
            self.assertTrue(all(tok == pad_id for tok in result['input_ids'][i][length:]))
            self.assertTrue(all(m == 0 for m in result['attention_mask'][i][length:]))


if __name__ == '__main__':
    unittest.main()
