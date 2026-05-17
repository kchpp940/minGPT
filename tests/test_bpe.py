"""
Test the BPE tokenizer for edge cases and boundary conditions
"""

import unittest
import torch
from mingpt.bpe import Encoder, BPETokenizer, get_encoder, get_pairs, bytes_to_unicode


class TestBPEUtils(unittest.TestCase):
    """Test utility functions"""

    def test_get_pairs_empty(self):
        """Test get_pairs with empty input"""
        self.assertEqual(get_pairs([]), set())
        self.assertEqual(get_pairs(()), set())
        self.assertEqual(get_pairs(''), set())

    def test_get_pairs_single_char(self):
        """Test get_pairs with single character"""
        self.assertEqual(get_pairs(['a']), set())
        self.assertEqual(get_pairs(('a',)), set())
        self.assertEqual(get_pairs('a'), set())

    def test_get_pairs_normal(self):
        """Test get_pairs with normal input"""
        self.assertEqual(get_pairs(['a', 'b', 'c']), {('a', 'b'), ('b', 'c')})
        self.assertEqual(get_pairs('ab'), {('a', 'b')})

    def test_bytes_to_unicode(self):
        """Test bytes_to_unicode returns valid mapping"""
        mapping = bytes_to_unicode()
        self.assertEqual(len(mapping), 256)
        for b in range(256):
            self.assertIn(b, mapping)
            self.assertIsInstance(mapping[b], str)


class TestEncoderEdgeCases(unittest.TestCase):
    """Test Encoder class edge cases"""

    @classmethod
    def setUpClass(cls):
        cls.encoder = get_encoder()

    def test_bpe_empty_string(self):
        """Test bpe with empty string"""
        result = self.encoder.bpe('')
        self.assertEqual(result, '')

    def test_bpe_single_char(self):
        """Test bpe with single character"""
        result = self.encoder.bpe('a')
        self.assertEqual(result, 'a')

    def test_bpe_non_string_input(self):
        """Test bpe with non-string input raises TypeError"""
        with self.assertRaises(TypeError):
            self.encoder.bpe(123)
        with self.assertRaises(TypeError):
            self.encoder.bpe(None)
        with self.assertRaises(TypeError):
            self.encoder.bpe(['a', 'b'])

    def test_bpe_cache_not_infinite(self):
        """Test that cache doesn't grow indefinitely"""
        enc = Encoder(self.encoder.encoder, list(self.encoder.bpe_ranks.keys()))
        for i in range(20000):
            token = f'Ġtest{i}unique'
            enc.bpe(token)
        self.assertLessEqual(len(enc.cache), enc.max_cache_size)

    def test_encode_empty_string(self):
        """Test encode with empty string"""
        result = self.encoder.encode('')
        self.assertEqual(result, [])

    def test_encode_non_string(self):
        """Test encode with non-string input"""
        with self.assertRaises(TypeError):
            self.encoder.encode(123)
        with self.assertRaises(TypeError):
            self.encoder.encode(None)

    def test_encode_unicode(self):
        """Test encode with various unicode characters"""
        texts = [
            "Hello World",
            "こんにちは世界",
            "Привет мир",
            "🎉✨🔥",
            "a\0b",
        ]
        for text in texts:
            encoded = self.encoder.encode(text)
            self.assertIsInstance(encoded, list)
            self.assertTrue(all(isinstance(x, int) for x in encoded))

    def test_encode_invalid_surrogate(self):
        """Test encode with invalid surrogate raises ValueError"""
        with self.assertRaises(ValueError):
            self.encoder.encode("x\uD800y")

    def test_decode_empty_list(self):
        """Test decode with empty list"""
        result = self.encoder.decode([])
        self.assertEqual(result, '')

    def test_decode_non_list(self):
        """Test decode with non-list input"""
        with self.assertRaises(TypeError):
            self.encoder.decode(123)
        with self.assertRaises(TypeError):
            self.encoder.decode('invalid')

    def test_decode_invalid_token_id(self):
        """Test decode with invalid token id raises clear ValueError"""
        with self.assertRaises(ValueError) as cm:
            self.encoder.decode([999999])
        self.assertIn('999999', str(cm.exception))
        self.assertIn('Valid range', str(cm.exception))

    def test_decode_negative_token_id(self):
        """Test decode with negative token id"""
        with self.assertRaises(ValueError) as cm:
            self.encoder.decode([-1])
        self.assertIn('-1', str(cm.exception))

    def test_decode_non_integer_token(self):
        """Test decode with non-integer tokens"""
        with self.assertRaises(TypeError) as cm:
            self.encoder.decode(['invalid'])
        self.assertIn('index 0', str(cm.exception))

    def test_roundtrip_normal_text(self):
        """Test that encoding then decoding returns original text"""
        texts = [
            "Hello World!",
            "The quick brown fox jumps over the lazy dog",
            "12345",
            "!@#$%^&*()",
            "   ",
            "Hello\nWorld\t!",
        ]
        for text in texts:
            encoded = self.encoder.encode(text)
            decoded = self.encoder.decode(encoded)
            self.assertEqual(text, decoded)

    def test_roundtrip_long_text(self):
        """Test roundtrip with long repetitive text"""
        long_text = "Hello " * 1000
        encoded = self.encoder.encode(long_text)
        decoded = self.encoder.decode(encoded)
        self.assertEqual(long_text, decoded)


class TestBPETokenizerEdgeCases(unittest.TestCase):
    """Test BPETokenizer wrapper class edge cases"""

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = BPETokenizer()

    def test_call_non_string(self):
        """Test __call__ with non-string input"""
        with self.assertRaises(TypeError):
            self.tokenizer(123)
        with self.assertRaises(TypeError):
            self.tokenizer(None)

    def test_call_invalid_return_tensors(self):
        """Test __call__ with invalid return_tensors"""
        with self.assertRaises(ValueError):
            self.tokenizer("Hello", return_tensors='tf')

    def test_call_returns_tensor(self):
        """Test __call__ returns correct tensor"""
        result = self.tokenizer("Hello World")
        self.assertIsInstance(result, torch.Tensor)
        self.assertEqual(result.ndim, 2)
        self.assertEqual(result.dtype, torch.long)

    def test_decode_non_tensor(self):
        """Test decode with non-tensor input"""
        with self.assertRaises(TypeError):
            self.tokenizer.decode([1, 2, 3])
        with self.assertRaises(TypeError):
            self.tokenizer.decode("invalid")

    def test_decode_wrong_dimensions(self):
        """Test decode with wrong tensor dimensions"""
        with self.assertRaises(ValueError):
            self.tokenizer.decode(torch.tensor([[1, 2, 3]]))

    def test_decode_wrong_dtype(self):
        """Test decode with wrong dtype"""
        with self.assertRaises(TypeError):
            self.tokenizer.decode(torch.tensor([1.0, 2.0, 3.0]))

    def test_tokenizer_roundtrip(self):
        """Test tokenizer roundtrip"""
        text = "Hello, this is a test of the tokenizer!"
        encoded = self.tokenizer(text)
        decoded = self.tokenizer.decode(encoded[0])
        self.assertEqual(text, decoded)

    def test_tokenizer_decode_invalid_token(self):
        """Test BPETokenizer decode with invalid token id raises ValueError"""
        invalid_idx = torch.tensor([999999], dtype=torch.long)
        with self.assertRaises(ValueError) as cm:
            self.tokenizer.decode(invalid_idx)
        self.assertIn('999999', str(cm.exception))

    def test_tokenizer_decode_negative_token(self):
        """Test BPETokenizer decode with negative token id"""
        invalid_idx = torch.tensor([-1], dtype=torch.long)
        with self.assertRaises(ValueError) as cm:
            self.tokenizer.decode(invalid_idx)
        self.assertIn('-1', str(cm.exception))


if __name__ == '__main__':
    unittest.main()
