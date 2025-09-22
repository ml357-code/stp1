import torch
import torch.nn as nn
from sklearn.metrics import precision_score, recall_score, f1_score
from tqdm import tqdm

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

        # 简单验证（按 loss 记录最佳，不打印）
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for X, y in val_loader:
                X = X.to(device=device, dtype=torch.float)
                y = y.to(device=device, dtype=torch.long)
                loss = ce(model(X), y)
                tot += float(loss.item()) * y.size(0)
                n += y.size(0)
        val_loss = tot / max(1, n)
        best = min(best, val_loss)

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

    import numpy as np
    y_true = np.array(y_true, int); y_pred = np.array(y_pred, int)
    acc  = float((y_true == y_pred).mean())
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=1)
    rec  = recall_score(   y_true, y_pred, average='weighted', zero_division=1)
    f1   = f1_score(      y_true, y_pred, average='weighted', zero_division=1)
    return tot / max(1, n), acc, prec, rec, f1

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
