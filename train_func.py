# train_func.py
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm

# -------------------- 训练/测试（保持原始四项指标 + 进度条） --------------------
def train_one_client(train_loader, val_loader, epochs, model, device,
                     lr=1e-3, wd=1e-2, class_weight=None, show_pbar=True):
    model.to(device).train()
    ce = nn.CrossEntropyLoss(weight=class_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best = float('inf')

    for ep in range(epochs):
        model.train()
        it = tqdm(train_loader, desc=f"Train ep {ep+1}/{epochs}", leave=False) if show_pbar else train_loader
        for X, y in it:
            X = X.to(device=device, dtype=torch.float)
            y = y.to(device=device, dtype=torch.long)
            loss = ce(model(X), y)
            opt.zero_grad()
            loss.backward()
            opt.step()

        # 验证（记录最优，不打印）
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for X, y in val_loader:
                X = X.to(device=device, dtype=torch.float)
                y = y.to(device=device, dtype=torch.long)
                loss = ce(model(X), y)
                tot += float(loss.item()) * y.size(0)
                n += y.size(0)
        best = min(best, tot / max(1, n))

    return best

@torch.no_grad()
def test(loader, model, device):
    model.eval()
    ce = nn.CrossEntropyLoss()
    tot, n = 0.0, 0
    y_true, y_pred = [], []
    for X, y in loader:
        X = X.to(device=device, dtype=torch.float)
        y = y.to(device=device, dtype=torch.long)
        logits = model(X)
        loss = ce(logits, y)
        tot += float(loss.item()) * y.size(0); n += y.size(0)
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
        y_true.extend(y.cpu().tolist())

    if len(y_true) == 0:
        return 0.0, 0.0, 0.0, 0.0

    y_true = np.array(y_true, int); y_pred = np.array(y_pred, int)
    acc  = float((y_true == y_pred).mean())
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=1)
    rec  = recall_score(   y_true, y_pred, average='weighted', zero_division=1)
    f1   = f1_score(      y_true, y_pred, average='weighted', zero_division=1)
    return tot / max(1, n), acc, prec, rec, f1

# -------------------- s_k 所需的两个组件 --------------------
@torch.no_grad()
def compute_per_class_losses(model, loader, device):
    """
    返回 {class_id: CE均值}, total_CE；供 CAW 估计 s_k（Binary: 只会用到类1）。
    *不打印* 任何日志。
    """
    model.eval()
    ce_none = nn.CrossEntropyLoss(reduction='none')
    per_sum, per_cnt = {}, {}
    tot_sum, tot_cnt = 0.0, 0
    for X, y in loader:
        X = X.to(device=device, dtype=torch.float)
        y = y.to(device=device, dtype=torch.long)
        logits = model(X)
        loss_vec = ce_none(logits, y)  # (B,)
        for c in [0, 1]:
            m = (y == c)
            if m.any():
                s = float(loss_vec[m].sum().item())
                n = int(m.sum().item())
                per_sum[c] = per_sum.get(c, 0.0) + s
                per_cnt[c] = per_cnt.get(c, 0) + n
        tot_sum += float(loss_vec.sum().item())
        tot_cnt += int(y.numel())
    per_cls = {c: (per_sum[c] / max(1, per_cnt[c])) for c in per_sum.keys()}
    total = tot_sum / max(1, tot_cnt)
    return per_cls, total

@torch.no_grad()
def compute_cluster_difficulty_from_loader(loader, max_k=8):
    """
    使用“验证集的**正类(1)**样本”的输入（展平后）做 MiniBatchKMeans，
    返回一个标量：簇内平均距离（归一化到 [0,1]）。
    若无正类样本，返回 0（由调用侧用 s_floor 兜底）。
    """
    X_pos = []
    for X, y in loader:
        # X:(B,1,H,W) -> 展平到 (B, H*W)
        Xf = X.reshape(X.size(0), -1).cpu().numpy()
        y_ = y.cpu().numpy()
        mask = (y_ == 1)
        if mask.any():
            X_pos.append(Xf[mask])
    if not X_pos:
        return 0.0
    X_pos = np.concatenate(X_pos, axis=0)  # (N_pos, D)

    N = X_pos.shape[0]
    if N < 10:
        # 样本极少，视为困难，返回较高值
        return 1.0

    # 标准化
    mu = X_pos.mean(axis=0, keepdims=True)
    std = X_pos.std(axis=0, keepdims=True) + 1e-6
    Z = (X_pos - mu) / std

    # 簇数自适应但不超过 max_k
    k = int(max(1, min(max_k, np.sqrt(N))))
    kmeans = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=min(1024, N))
    labels = kmeans.fit_predict(Z)
    centers = kmeans.cluster_centers_[labels]
    d = np.linalg.norm(Z - centers, axis=1)  # 每点到其簇中心距离

    # 归一化（robust）：用 95 分位数作尺度
    s = d.mean()
    scale = np.percentile(d, 95) + 1e-6
    return float(np.clip(s / scale, 0.0, 1.0))
