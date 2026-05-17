import torch
import torch.nn.functional as F

# -----------------------------------------------------------------------------
# 参数校验（共享口径）

def validate_sampling_args(temperature=1.0, top_k=None, top_p=None):
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if top_k is not None and top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    if top_p is not None and not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")

# -----------------------------------------------------------------------------
# Logits 处理

def apply_temperature(logits, temperature):
    return logits / temperature

def apply_top_k(logits, top_k):
    if top_k is None:
        return logits
    v, _ = torch.topk(logits, top_k)
    logits[logits < v[:, [-1]]] = -float('Inf')
    return logits

def apply_top_p(logits, top_p):
    if top_p is None:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    sorted_indices_to_remove = cumulative_probs > top_p
    sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
    sorted_indices_to_remove[:, 0] = 0
    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
    logits[indices_to_remove] = -float('Inf')
    return logits

# -----------------------------------------------------------------------------
# 采样策略

def sample_greedy(logits):
    probs = F.softmax(logits, dim=-1)
    _, idx_next = torch.topk(probs, k=1, dim=-1)
    return idx_next

def sample_multinomial(logits):
    probs = F.softmax(logits, dim=-1)
    idx_next = torch.multinomial(probs, num_samples=1)
    return idx_next

# -----------------------------------------------------------------------------
# 主采样入口

def sample_next_token(logits, temperature=1.0, top_k=None, top_p=None, do_sample=False):
    logits = apply_temperature(logits, temperature)
    logits = apply_top_k(logits, top_k)
    logits = apply_top_p(logits, top_p)

    if do_sample:
        return sample_multinomial(logits)
    else:
        return sample_greedy(logits)
