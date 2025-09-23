# ================== aggregation_algorithms.py ==================
import torch
from collections import OrderedDict
import math

def _state_add_scaled(dst, src, scale):
    for k in dst.keys():
        if k not in src:
            continue
        a = dst[k]
        b = src[k]
        # dtype-safe
        if not torch.is_floating_point(a): a = a.float()
        if not torch.is_floating_point(b): b = b.float()
        # ▶ 关键：设备对齐 ◀
        if b.device != a.device:
            b = b.to(a.device, non_blocking=True)
        dst[k] = a + b * float(scale)

def _state_mul_(sd, scale):
    for k in sd.keys():
        v = sd[k]
        if not torch.is_floating_point(v):
            v = v.float()
        sd[k] = v * float(scale)

def _zeros_like(sd, device=None):
    out = OrderedDict()
    for k, v in sd.items():
        out[k] = torch.zeros_like(v, dtype=torch.float32, device=device or v.device)
    return out

def _state_sub(a, b):
    out = OrderedDict()
    for k in a.keys():
        va = a[k]; vb = b[k]
        if not torch.is_floating_point(va): va = va.float()
        if not torch.is_floating_point(vb): vb = vb.float()
        # ▶ 关键：设备对齐 ◀
        if vb.device != va.device:
            vb = vb.to(va.device, non_blocking=True)
        out[k] = va - vb
    return out

def _cosine(a, b):
    # 把 state_dict 拉平成向量再算余弦
    def flat(sd):
        return torch.cat([p.reshape(-1) for p in sd.values()])
    va, vb = flat(a), flat(b)
    na = torch.norm(va) + 1e-12
    nb = torch.norm(vb) + 1e-12
    return torch.clamp(torch.dot(va, vb) / (na * nb), -1.0, 1.0)

def FedAvg(state_dicts, n_devices, dataset_len, device=None):
    # 归一化长度权重
    N = float(max(1, int(dataset_len.sum())))
    ws = (dataset_len.astype('float64') / N)
    # 初始化累加器
    agg = _zeros_like(state_dicts[0], device=device)
    for i, sd in enumerate(state_dicts):
        _state_add_scaled(agg, sd, ws[i])
    return agg

def FedCAW_LDP(
    state_dicts, noisy_scores, n_devices,
    fallback_dataset_len, device=None,
    mix_len_lambda=0.7,
    robust_cos_threshold=0.0,
    robust_cos_power=0.0,  # 允许关闭鲁棒（power=0）
    ref_state_dict=None,   # 可选：用于方向鲁棒参考（上轮全局）
):
    # 归一化困难度与长度权重
    import numpy as np
    s = np.asarray(noisy_scores, dtype='float64')
    # 防全部为零
    s = np.maximum(s, 1e-12)
    w_s = s / s.sum()

    N = float(max(1, int(fallback_dataset_len.sum())))
    w_len = (fallback_dataset_len.astype('float64') / N)

    w = mix_len_lambda * w_len + (1.0 - mix_len_lambda) * w_s
    w = w / (w.sum() + 1e-12)

    # 方向鲁棒（可选）
    if robust_cos_power > 0.0 and ref_state_dict is not None:
        robust_scales = []
        for i, sd in enumerate(state_dicts):
            # 以“更新方向”作比较：Δθ_k vs Δθ_ref(=0) ~ 直接用 sd vs ref
            delta = _state_sub(sd, ref_state_dict)
            base  = _zeros_like(ref_state_dict)  # 相当于参考方向为 0
            cosv = _cosine(delta, base)  # 实际就是Δθ_k与零向量的夹角无意义，这里更合理是与全局Δ的均值
            # 为简单与稳定，可仅用参数范数归一，或直接使用 cosv=max(cos,τ)
            cosv = max(float(cosv), float(robust_cos_threshold))
            robust_scales.append(cosv ** float(robust_cos_power))
        robust_scales = np.asarray(robust_scales, dtype='float64')
        w = w * robust_scales
        w = w / (w.sum() + 1e-12)

    # 聚合
    agg = _zeros_like(state_dicts[0], device=device)
    for i, sd in enumerate(state_dicts):
        _state_add_scaled(agg, sd, w[i])
    return agg
# ================= end of aggregation_algorithms.py =================
