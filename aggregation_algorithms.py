# aggregation_algorithms.py
import numpy as np
import torch

def FedAvg(state_dicts, n_devices, dataset_len, device):
    """按样本数加权平均。修复了 numpy/torch 类型设备混用问题。"""
    updated = {k: v.clone().to(device) for k, v in state_dicts[0].items()}
    total = float(np.sum(dataset_len))
    for layer in state_dicts[0].keys():
        agg = torch.zeros_like(state_dicts[0][layer], device=device)
        for dev in range(n_devices):
            w = float(dataset_len[dev]) / total if total > 0 else 1.0/n_devices
            agg = agg + w * state_dicts[dev][layer].to(device)
        updated[layer] = agg
    return updated

def FedCAW_LDP(state_dicts, noisy_scores, n_devices, fallback_dataset_len=None, device=torch.device('cpu')):
    """
    LDP 类别感知权重聚合：使用客户端加噪标量 ŝ_k 作为聚合权重。
    若噪声导致 sum≈0，则回退到样本数加权或等权。
    """
    updated = {k: v.clone().to(device) for k, v in state_dicts[0].items()}
    scores = np.array(noisy_scores, dtype=np.float64)
    scores = np.maximum(scores, 0.0)
    total = scores.sum()
    if total < 1e-12:
        if fallback_dataset_len is not None and np.sum(fallback_dataset_len) > 0:
            weights = np.array(fallback_dataset_len, dtype=np.float64)
            weights = weights / weights.sum()
        else:
            weights = np.ones(n_devices, dtype=np.float64)/n_devices
    else:
        weights = scores / total

    for layer in state_dicts[0].keys():
        agg = torch.zeros_like(state_dicts[0][layer], device=device)
        for k in range(n_devices):
            agg = agg + torch.tensor(weights[k], dtype=agg.dtype, device=device) * state_dicts[k][layer].to(device)
        updated[layer] = agg
    return updated
