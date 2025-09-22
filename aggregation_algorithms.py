import torch
import numpy as np

def _copy_state(sd):
    return {k: v.clone().detach() for k, v in sd.items()}

def _zeros_like_float(sd_ref):
    out = {}
    for k, v in sd_ref.items():
        if torch.is_floating_point(v):
            out[k] = torch.zeros_like(v)
        else:
            # 非浮点（如 num_batches_tracked: int64）保持形状，取参考值
            out[k] = v.clone().detach()
    return out

def _accumulate_float(dst, src, weight: float):
    # 仅对浮点做加权和；非浮点保持不变
    for k in dst.keys():
        v = src[k]
        if torch.is_floating_point(v):
            dst[k].add_(v, alpha=float(weight))

def FedAvg(state_dicts, n_devices, dataset_len, device='cpu'):
    w = dataset_len.astype(float)
    w = w / max(1.0, w.sum())
    agg = _zeros_like_float(state_dicts[0])
    for sd, wi in zip(state_dicts, w.tolist()):
        _accumulate_float(agg, sd, wi)
    return agg

def FedCAW_LDP(state_dicts, noisy_scores, n_devices,
               fallback_dataset_len, device='cpu',
               mix_len_lambda=0.9, mix_len_beta=0.5):
    """
    稳健版 CAW：长度权重 len_w 与噪声分数权重 s_w 线性混合（只对浮点参数聚合）。
    """
    # 长度权重
    len_w = fallback_dataset_len.astype(float)
    len_w = len_w / max(1.0, len_w.sum())

    # 分数权重（shift 到非负后归一化）
    s = np.array(noisy_scores, dtype=float)
    s = s - s.min()
    if s.sum() <= 1e-12:
        s_w = np.ones_like(s) / len(s)
    else:
        s_w = s / s.sum()

    w = mix_len_lambda * len_w + (1.0 - mix_len_lambda) * s_w
    w = w / max(1e-12, w.sum())

    agg = _zeros_like_float(state_dicts[0])
    for sd, wi in zip(state_dicts, w.tolist()):
        _accumulate_float(agg, sd, wi)
    return agg
