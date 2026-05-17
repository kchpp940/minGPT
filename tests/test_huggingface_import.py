"""
Ensure that we can load huggingface/transformer GPTs into minGPT
"""

import unittest
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from mingpt.model import GPT
from mingpt.bpe import BPETokenizer
# -----------------------------------------------------------------------------

class TestHuggingFaceImport(unittest.TestCase):

    def test_parameters_separated_from_buffers(self):
        model_type = 'gpt2'
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)

        hf_params = dict(model_hf.named_parameters())
        hf_buffers = dict(model_hf.named_buffers())
        hf_state_dict = model_hf.state_dict()

        for name in hf_params:
            self.assertIn(name, hf_state_dict)
        for name in hf_buffers:
            self.assertIn(name, hf_state_dict)

        overlap = set(hf_params.keys()) & set(hf_buffers.keys())
        self.assertEqual(len(overlap), 0, "Parameters and buffers should be disjoint")

    def test_weight_values_match(self):
        model_type = 'gpt2'
        model = GPT.from_pretrained(model_type)
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)

        sd = model.state_dict()
        hf_params = dict(model_hf.named_parameters())

        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        tied_params = {'lm_head.weight': 'transformer.wte.weight'}

        for k, _ in model.named_parameters():
            hf_key = tied_params.get(k, k)
            self.assertIn(hf_key, hf_params, f"minGPT parameter {k} (mapped to HF {hf_key}) not found in HF parameters")
            if any(k.endswith(w) for w in transposed):
                self.assertTrue(torch.allclose(sd[k], hf_params[hf_key].t()),
                    f"Weight mismatch for transposed key: {k}")
            else:
                self.assertTrue(torch.allclose(sd[k], hf_params[hf_key]),
                    f"Weight mismatch for key: {k} (HF key: {hf_key})")

    def test_gpt2_logits_match(self):
        model_type = 'gpt2'
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        prompt = "Hello!!!!!!!!!? 🤗, my dog is a little"

        model = GPT.from_pretrained(model_type)
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)

        model.to(device)
        model_hf.to(device)

        model.eval()
        model_hf.eval()

        tokenizer = BPETokenizer()
        x1 = tokenizer(prompt).to(device)

        tokenizer_hf = GPT2Tokenizer.from_pretrained(model_type)
        model_hf.config.pad_token_id = model_hf.config.eos_token_id
        encoded_input = tokenizer_hf(prompt, return_tensors='pt').to(device)
        x2 = encoded_input['input_ids']

        logits1, loss = model(x1)
        logits2 = model_hf(x2).logits
        self.assertTrue(torch.allclose(logits1, logits2))

        y1 = model.generate(x1, max_new_tokens=20, do_sample=False)[0]
        y2 = model_hf.generate(x2, max_new_tokens=20, do_sample=False)[0]
        self.assertTrue(torch.equal(y1, y2))

        out1 = tokenizer.decode(y1.cpu().squeeze())
        out2 = tokenizer_hf.decode(y2.cpu().squeeze())
        self.assertTrue(out1 == out2)

if __name__ == '__main__':
    unittest.main()
