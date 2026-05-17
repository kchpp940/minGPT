import pytest
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from mingpt.trainer import Trainer


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 1)

    def forward(self, x, y=None):
        logits = self.linear(x)
        if y is not None:
            loss = nn.MSELoss()(logits, y)
            return logits, loss
        return logits

    def configure_optimizers(self, config):
        return torch.optim.SGD(self.parameters(), lr=config.learning_rate)


class TokenModel(nn.Module):
    def __init__(self, vocab_size=10, n_embd=12):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, n_embd)
        self.linear = nn.Linear(n_embd, vocab_size)

    def forward(self, x, y=None):
        B, T = x.size()
        emb = self.embedding(x)
        logits = self.linear(emb)
        if y is not None:
            loss = nn.CrossEntropyLoss(ignore_index=-1)(logits.view(-1, logits.size(-1)), y.view(-1))
            return logits, loss
        return logits

    def configure_optimizers(self, config):
        return torch.optim.SGD(self.parameters(), lr=config.learning_rate)


class SimpleDataset(Dataset):
    def __init__(self, size=100, seed=42):
        g = torch.Generator()
        g.manual_seed(seed)
        self.data = torch.randn(size, 10, generator=g)
        self.targets = torch.randn(size, 1, generator=g)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]


class TokenDataset(Dataset):
    def __init__(self, size=100, seq_len=5, vocab_size=10, seed=42, mask_pattern=None):
        g = torch.Generator()
        g.manual_seed(seed)
        self.data = torch.randint(0, vocab_size, (size, seq_len), generator=g)
        self.targets = torch.randint(0, vocab_size, (size, seq_len), generator=g)
        if mask_pattern is not None:
            for i in range(size):
                mask = mask_pattern[i % len(mask_pattern)]
                for j, m in enumerate(mask):
                    if not m:
                        self.targets[i, j] = -1

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]


class TestGradientAccumulation:

    def test_default_config_has_gradient_accumulation_steps(self):
        config = Trainer.get_default_config()
        assert hasattr(config, 'gradient_accumulation_steps')
        assert config.gradient_accumulation_steps == 1

    @pytest.mark.parametrize("invalid_value", [0, -1, 1.5, "2", None])
    def test_invalid_gradient_accumulation_steps_raises(self, invalid_value):
        config = Trainer.get_default_config()
        config.gradient_accumulation_steps = invalid_value
        config.num_workers = 0
        model = SimpleModel()
        dataset = SimpleDataset(size=10)
        with pytest.raises(ValueError):
            Trainer(config, model, dataset)

    def test_gradient_scaling_with_equal_batch_sizes(self):
        torch.manual_seed(42)

        model = SimpleModel()
        dataset = SimpleDataset(size=6, seed=42)
        loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=False)

        batches = list(loader)
        assert len(batches) == 3

        model.zero_grad()
        total_loss_sum = 0.0
        total_weight = 0
        for i in range(3):
            x, y = batches[i]
            batch_size = x.size(0)
            logits, loss = model(x, y)
            loss = loss * batch_size
            loss.backward()
            total_loss_sum += loss.detach()
            total_weight += batch_size

        for param in model.parameters():
            if param.grad is not None:
                param.grad /= total_weight

        avg_loss = total_loss_sum / total_weight

        model_ref = SimpleModel()
        model_ref.load_state_dict(model.state_dict())
        model_ref.zero_grad()

        x_all = torch.cat([b[0] for b in batches], dim=0)
        y_all = torch.cat([b[1] for b in batches], dim=0)
        logits_ref, loss_ref = model_ref(x_all, y_all)
        loss_ref.backward()

        for p, p_ref in zip(model.parameters(), model_ref.parameters()):
            if p.grad is not None and p_ref.grad is not None:
                diff = torch.abs(p.grad - p_ref.grad).max().item()
                assert diff < 1e-5, f"Gradient mismatch: {diff}"

        loss_diff = torch.abs(avg_loss - loss_ref).item()
        assert loss_diff < 1e-5, f"Loss mismatch: {loss_diff}"

    def test_gradient_scaling_with_unequal_batch_sizes(self):
        torch.manual_seed(42)

        model = SimpleModel()
        dataset = SimpleDataset(size=7, seed=42)
        loader = torch.utils.data.DataLoader(dataset, batch_size=3, shuffle=False, drop_last=False)

        batches = list(loader)
        assert len(batches) == 3
        assert batches[0][0].size(0) == 3
        assert batches[1][0].size(0) == 3
        assert batches[2][0].size(0) == 1

        model.zero_grad()
        total_loss_sum = 0.0
        total_weight = 0
        for i in range(3):
            x, y = batches[i]
            batch_size = x.size(0)
            logits, loss = model(x, y)
            loss = loss * batch_size
            loss.backward()
            total_loss_sum += loss.detach()
            total_weight += batch_size

        for param in model.parameters():
            if param.grad is not None:
                param.grad /= total_weight

        avg_loss = total_loss_sum / total_weight

        model_ref = SimpleModel()
        model_ref.load_state_dict(model.state_dict())
        model_ref.zero_grad()

        x_all = torch.cat([b[0] for b in batches], dim=0)
        y_all = torch.cat([b[1] for b in batches], dim=0)
        logits_ref, loss_ref = model_ref(x_all, y_all)
        loss_ref.backward()

        for p, p_ref in zip(model.parameters(), model_ref.parameters()):
            if p.grad is not None and p_ref.grad is not None:
                diff = torch.abs(p.grad - p_ref.grad).max().item()
                assert diff < 1e-5, f"Gradient mismatch: {diff}"

        loss_diff = torch.abs(avg_loss - loss_ref).item()
        assert loss_diff < 1e-5, f"Loss mismatch: {loss_diff}"

    def test_gradient_scaling_with_partial_accumulation(self):
        torch.manual_seed(42)

        model = SimpleModel()
        dataset = SimpleDataset(size=5, seed=42)
        loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=False)

        batches = list(loader)
        assert len(batches) == 3

        num_micro_steps = 2

        model.zero_grad()
        total_loss_sum = 0.0
        total_weight = 0
        for i in range(num_micro_steps):
            x, y = batches[i]
            batch_size = x.size(0)
            logits, loss = model(x, y)
            loss = loss * batch_size
            loss.backward()
            total_loss_sum += loss.detach()
            total_weight += batch_size

        for param in model.parameters():
            if param.grad is not None:
                param.grad /= total_weight

        avg_loss = total_loss_sum / total_weight

        model_ref = SimpleModel()
        model_ref.load_state_dict(model.state_dict())
        model_ref.zero_grad()

        x_all = torch.cat([b[0] for b in batches[:num_micro_steps]], dim=0)
        y_all = torch.cat([b[1] for b in batches[:num_micro_steps]], dim=0)
        logits_ref, loss_ref = model_ref(x_all, y_all)
        loss_ref.backward()

        for p, p_ref in zip(model.parameters(), model_ref.parameters()):
            if p.grad is not None and p_ref.grad is not None:
                diff = torch.abs(p.grad - p_ref.grad).max().item()
                assert diff < 1e-5, f"Gradient mismatch: {diff}"

        loss_diff = torch.abs(avg_loss - loss_ref).item()
        assert loss_diff < 1e-5, f"Loss mismatch: {loss_diff}"

    def test_gradient_scaling_with_valid_tokens(self):
        torch.manual_seed(42)

        vocab_size = 10
        seq_len = 5
        model = TokenModel(vocab_size=vocab_size, n_embd=12)

        mask_pattern = [
            [True, True, True, True, True],
            [True, True, False, False, False],
            [True, True, True, False, False],
        ]
        dataset = TokenDataset(size=6, seq_len=seq_len, vocab_size=vocab_size, seed=42, mask_pattern=mask_pattern)
        loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=False)

        batches = list(loader)
        assert len(batches) == 3

        model.zero_grad()
        total_loss_sum = 0.0
        total_weight = 0
        for i in range(3):
            x, y = batches[i]
            logits, loss = model(x, y)
            valid_tokens = (y != -1).sum()
            weight = valid_tokens.float()
            loss = loss * weight
            loss.backward()
            total_loss_sum += loss.detach()
            total_weight += weight.item()

        for param in model.parameters():
            if param.grad is not None:
                param.grad /= total_weight

        avg_loss = total_loss_sum / total_weight

        model_ref = TokenModel(vocab_size=vocab_size, n_embd=12)
        model_ref.load_state_dict(model.state_dict())
        model_ref.zero_grad()

        x_all = torch.cat([b[0] for b in batches], dim=0)
        y_all = torch.cat([b[1] for b in batches], dim=0)
        logits_ref, loss_ref = model_ref(x_all, y_all)
        loss_ref.backward()

        for p, p_ref in zip(model.parameters(), model_ref.parameters()):
            if p.grad is not None and p_ref.grad is not None:
                diff = torch.abs(p.grad - p_ref.grad).max().item()
                assert diff < 1e-5, f"Gradient mismatch: {diff}"

        loss_diff = torch.abs(avg_loss - loss_ref).item()
        assert loss_diff < 1e-5, f"Loss mismatch: {loss_diff}"

    def test_gradient_scaling_with_unequal_valid_tokens(self):
        torch.manual_seed(42)

        vocab_size = 10
        seq_len = 5
        model = TokenModel(vocab_size=vocab_size, n_embd=12)

        dataset1 = TokenDataset(size=2, seq_len=seq_len, vocab_size=vocab_size, seed=42,
                                mask_pattern=[[True, True, True, True, True]])
        dataset2 = TokenDataset(size=2, seq_len=seq_len, vocab_size=vocab_size, seed=43,
                                mask_pattern=[[True, True, False, False, False]])

        loader1 = torch.utils.data.DataLoader(dataset1, batch_size=2, shuffle=False)
        loader2 = torch.utils.data.DataLoader(dataset2, batch_size=2, shuffle=False)

        batch1 = next(iter(loader1))
        batch2 = next(iter(loader2))

        batches = [batch1, batch2]

        model.zero_grad()
        total_loss_sum = 0.0
        total_weight = 0
        for x, y in batches:
            logits, loss = model(x, y)
            valid_tokens = (y != -1).sum()
            weight = valid_tokens.float()
            loss = loss * weight
            loss.backward()
            total_loss_sum += loss.detach()
            total_weight += weight.item()

        for param in model.parameters():
            if param.grad is not None:
                param.grad /= total_weight

        avg_loss = total_loss_sum / total_weight

        model_ref = TokenModel(vocab_size=vocab_size, n_embd=12)
        model_ref.load_state_dict(model.state_dict())
        model_ref.zero_grad()

        x_all = torch.cat([b[0] for b in batches], dim=0)
        y_all = torch.cat([b[1] for b in batches], dim=0)
        logits_ref, loss_ref = model_ref(x_all, y_all)
        loss_ref.backward()

        for p, p_ref in zip(model.parameters(), model_ref.parameters()):
            if p.grad is not None and p_ref.grad is not None:
                diff = torch.abs(p.grad - p_ref.grad).max().item()
                assert diff < 1e-5, f"Gradient mismatch: {diff}"

        loss_diff = torch.abs(avg_loss - loss_ref).item()
        assert loss_diff < 1e-5, f"Loss mismatch: {loss_diff}"

    def test_trainer_token_model_with_accumulation(self):
        torch.manual_seed(42)

        vocab_size = 10
        seq_len = 5
        model = TokenModel(vocab_size=vocab_size, n_embd=12)

        mask_pattern = [
            [True, True, True, True, True],
            [True, True, False, False, False],
        ]
        dataset = TokenDataset(size=10, seq_len=seq_len, vocab_size=vocab_size, seed=42, mask_pattern=mask_pattern)

        config = Trainer.get_default_config()
        config.batch_size = 2
        config.gradient_accumulation_steps = 3
        config.max_iters = 2
        config.learning_rate = 0.01
        config.num_workers = 0

        trainer = Trainer(config, model, dataset)
        losses = []

        def cb(t):
            losses.append(t.loss.item())

        trainer.set_callback('on_batch_end', cb)
        trainer.run()

        assert len(losses) == 2
        for loss in losses:
            assert isinstance(loss, float)
            assert loss > 0

    def test_gradient_accumulation_loss_logging(self):
        torch.manual_seed(42)
        model = SimpleModel()
        dataset = SimpleDataset(size=10, seed=42)

        config = Trainer.get_default_config()
        config.batch_size = 2
        config.gradient_accumulation_steps = 3
        config.max_iters = 2
        config.learning_rate = 0.01
        config.num_workers = 0

        trainer = Trainer(config, model, dataset)
        losses = []

        def cb(t):
            losses.append(t.loss.item())

        trainer.set_callback('on_batch_end', cb)
        trainer.run()

        assert len(losses) == 2
        for loss in losses:
            assert isinstance(loss, float)
            assert loss > 0

    def test_tail_batch_with_partial_accumulation(self):
        torch.manual_seed(42)

        model = SimpleModel()
        dataset = SimpleDataset(size=5, seed=42)

        config = Trainer.get_default_config()
        config.batch_size = 2
        config.gradient_accumulation_steps = 4
        config.max_iters = 1
        config.learning_rate = 0.01
        config.num_workers = 0

        trainer = Trainer(config, model, dataset)
        trainer.run()

        assert trainer.loss.item() > 0

    def test_trainer_runs_without_error(self):
        torch.manual_seed(42)

        model = SimpleModel()
        dataset = SimpleDataset(size=10, seed=42)

        config = Trainer.get_default_config()
        config.batch_size = 4
        config.gradient_accumulation_steps = 1
        config.max_iters = 2
        config.learning_rate = 0.01
        config.num_workers = 0

        trainer = Trainer(config, model, dataset)
        trainer.run()

        assert trainer.loss.item() > 0
        assert trainer.iter_num == 2
