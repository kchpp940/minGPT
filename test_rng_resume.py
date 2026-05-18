from mingpt.trainer import Trainer, TrainingState
from mingpt.utils import CfgNode as CN
import torch
import torch.nn as nn
import numpy as np
import random
import os

class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 1)
    def forward(self, x, y=None):
        logits = self.linear(x)
        loss = (logits.mean() - 1.0) ** 2 if y is not None else None
        return logits, loss
    def configure_optimizers(self, config):
        return torch.optim.AdamW(self.parameters(), lr=config.learning_rate)

class DeterministicDataset(torch.utils.data.Dataset):
    def __init__(self, size=100):
        self.size = size
        self.data = torch.randn(size, 10)
    def __len__(self):
        return self.size
    def __getitem__(self, idx):
        return self.data[idx], torch.tensor([0.0])

def sample_sequence(num_samples, seed):
    """使用 RandomSampler 采样，返回采样的索引序列"""
    torch.manual_seed(seed)
    dataset = DeterministicDataset(size=100)
    sampler = torch.utils.data.RandomSampler(dataset, replacement=True, num_samples=int(1e10))
    loader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=2, num_workers=0)
    it = iter(loader)
    indices = []
    for i in range(num_samples):
        try:
            x, y = next(it)
            # 通过检查数据值来反推索引（因为数据是确定性的）
            for j in range(len(dataset)):
                if torch.allclose(dataset[j][0], x[0]):
                    indices.append(j)
                    break
        except StopIteration:
            break
    return indices

if __name__ == '__main__':
    print("=== Test RNG Resume ===")

    # 测试 1: 直接比较 RNG 恢复后的采样序列
    print("\n--- Test 1: Sampling sequence consistency ---")
    torch.manual_seed(42)
    seq1 = sample_sequence(10, 42)
    print(f"Sequence from seed 42: {seq1}")

    # 保存 checkpoint 在第 3 个样本后
    torch.manual_seed(42)
    state = TrainingState()
    model = DummyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # 消耗 3 个样本
    dataset = DeterministicDataset(size=100)
    sampler = torch.utils.data.RandomSampler(dataset, replacement=True, num_samples=int(1e10))
    loader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=2, num_workers=0)
    it = iter(loader)
    for _ in range(3):
        next(it)

    # 保存 checkpoint
    state.iter_num = 3
    state.save_checkpoint(model, optimizer, "/tmp/rng_test.pt")

    # 记录此时的 RNG 状态下的采样
    seq_after_save = sample_sequence(5, 0)  # 继续采样
    # 不对，这样不对。让我们直接继续从当前 it 采样
    seq_after_save = []
    for _ in range(5):
        x, y = next(it)
        for j in range(len(dataset)):
            if torch.allclose(dataset[j][0], x[0]):
                seq_after_save.append(j)
                break
    print(f"Sequence after 3 samples: {seq_after_save}")

    # 现在恢复 checkpoint，看看采样序列是否一致
    print("\n--- Test 2: Resume sampling ---")
    state2 = TrainingState()
    model2 = DummyModel()
    optimizer2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    state2.load_checkpoint(model2, optimizer2, "/tmp/rng_test.pt", restore_rng=True)

    # 从恢复的 RNG 状态继续采样
    sampler2 = torch.utils.data.RandomSampler(dataset, replacement=True, num_samples=int(1e10))
    loader2 = torch.utils.data.DataLoader(dataset, sampler=sampler2, batch_size=2, num_workers=0)
    it2 = iter(loader2)
    seq_resumed = []
    for _ in range(5):
        x, y = next(it2)
        for j in range(len(dataset)):
            if torch.allclose(dataset[j][0], x[0]):
                seq_resumed.append(j)
                break
    print(f"Sequence after resume:  {seq_resumed}")
    print(f"Sequences match: {seq_after_save == seq_resumed}")

    os.remove("/tmp/rng_test.pt")

    if seq_after_save == seq_resumed:
        print("\n=== RNG RESUME TEST PASSED ===")
    else:
        print("\n=== RNG RESUME TEST FAILED ===")
