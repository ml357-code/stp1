# ============================== main.py ==============================
import os
# Windows + MKL 下避免 MiniBatchKMeans 的内存泄漏告警/开销
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

from dataloader.dataloader_cicids import dataset_cicids
from SEBlockmodel import seblockmodel
from train_func import (
    train_one_client, test,
    compute_per_class_losses, compute_cluster_difficulty_from_loader
)
from aggregation_algorithms import FedAvg, FedCAW_LDP

# ---------------- args ----------------
p = argparse.ArgumentParser()
p.add_argument('--dataset_dir', type=str, default='MachineLearningCVE')
p.add_argument('--n_devices', type=int, default=11)
p.add_argument('--algo', type=str, default='FedAvg', choices=['FedAvg','FedCAW_LDP'])
p.add_argument('--device', type=int, default=0)

p.add_argument('--n_rounds', type=int, default=5)
p.add_argument('--epochs', type=int, default=2)
p.add_argument('--batch_size', type=int, default=512)
p.add_argument('--lr', type=float, default=1e-3)
p.add_argument('--weight_decay', type=float, default=1e-2)

# FedCAW-LDP 参数（含 A1 + B3）
p.add_argument('--ldp_epsilon', type=float, default=20.0)
p.add_argument('--score_clip', type=float, default=1.0)
p.add_argument('--s_floor', type=float, default=0.05)
p.add_argument('--s_eta', type=float, default=0.7)          # s = eta*CE_pos + (1-eta)*ClusterDiff
p.add_argument('--mix_len_lambda', type=float, default=0.7)  # baseline lambda（若启用退火会覆盖）
p.add_argument('--robust_enable', type=str, default='False') # 先默认关闭鲁棒，稳定第一
p.add_argument('--robust_cos_threshold', type=float, default=0.0)
p.add_argument('--robust_cos_power', type=float, default=1.0)

# —— 新增：六条排雷开关 —— #
# 1) 小样本禁用聚类困难度（正类不足时不做KMeans）
p.add_argument('--caw_min_pos_for_cluster', type=int, default=50)
p.add_argument('--caw_neutral_cdiff', type=float, default=0.5)  # 中性值

# 2) 加噪后再裁剪
p.add_argument('--caw_after_noise_clip', type=str, default='True')

# 3) s_k 的 EMA 平滑
p.add_argument('--caw_ema_alpha', type=float, default=0.8)  # 1=全历史，0=全当轮；设置<0或>1视为关闭EMA

# 4) FedAvg 预热 + λ 退火
p.add_argument('--caw_warmup_rounds', type=int, default=0)   # 前若干轮强制 FedAvg
p.add_argument('--lambda_start', type=float, default=0.7)    # 退火起点
p.add_argument('--lambda_end', type=float, default=0.7)      # 退火终点（更偏困难端）

# 5) 鲁棒抑制：通过 robust_enable 控制（True 开启；默认 False）
#    若关闭则传递 robust_cos_power=0 到聚合函数

# 6) 方差门控：信号不可分或大面积回退则当轮直接 FedAvg
p.add_argument('--variance_gate_thresh', type=float, default=1e-4)  # var <= 阈值则触发
p.add_argument('--variance_gate_min_active', type=float, default=0.5)  # 中性/回退比例>=该阈值也触发

# 输出/保存
p.add_argument('--quiet_loader', type=str, default='True')
p.add_argument('--tb_path', type=str, default='tensorboard_FedAvg_ldp_epsilon50/')
p.add_argument('--weight_path', type=str, default='weights_FedAvg_ldp_epsilon50/')
p.add_argument('--eval_global_once', type=str, default='True')
# 早停与最佳
p.add_argument('--early_stop_on_tpr', type=str, default='True')
p.add_argument('--early_patience', type=int, default=3)
p.add_argument('--fpr_target', type=float, default=0.01)
p.add_argument('--best_ckpt_name', type=str, default='global_model_best.pt')

# 调试（默认不打印 s_k 等）
p.add_argument('--debug_scores', type=str, default='False')

args = p.parse_args()
args.quiet_loader = (args.quiet_loader == 'True')
args.eval_global_once = (args.eval_global_once == 'True')
args.early_stop_on_tpr = (args.early_stop_on_tpr == 'True')
args.caw_after_noise_clip = (args.caw_after_noise_clip == 'True')
args.robust_enable = (args.robust_enable == 'True')
args.debug_scores = (args.debug_scores == 'True')

device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
os.makedirs(args.tb_path, exist_ok=True)
os.makedirs(args.weight_path, exist_ok=True)
tb = SummaryWriter(args.tb_path)

N_CLASSES = 2

# ---------- 工具函数 ----------
def collate_to_1hw(batch):
    feats, labels = zip(*batch)
    X = torch.stack(feats, dim=0)  # (B,F)
    B, F = X.shape
    H = 10
    W = int(np.ceil(F / H))
    pad = H * W - F
    if pad > 0:
        X = torch.cat([X, torch.zeros(B, pad)], dim=1)
    X = X.view(B, 1, H, W)
    y = torch.tensor(labels, dtype=torch.long)
    return X, y

def build_model():
    return seblockmodel(n_classes=N_CLASSES)

@torch.no_grad()
def materialize_lazy(model):
    try:
        first_param = next(model.parameters())
        orig_device = first_param.device
    except StopIteration:
        orig_device = torch.device('cpu')
    model_cpu = model.to('cpu').eval()
    probe = dataset_cicids(device=0, train=True, dataset_loc=args.dataset_dir,
                           partition_mode='random_multi', n_devices=args.n_devices,
                           alpha=0.3, seed=42, binary=True, quiet=True)
    feat = probe[0][0]
    F = int(feat.numel()); H = 10; W = int(np.ceil(F/H))
    pad = H*W - F
    if pad > 0:
        feat = torch.cat([feat, torch.zeros(pad, dtype=feat.dtype)], dim=0)
    x0 = feat.view(1,1,H,W)
    _ = model_cpu(x0)
    model_cpu.train()
    model_cpu = model_cpu.to(orig_device)
    return model_cpu

def make_train_loader(train_set):
    labels_np = np.asarray(getattr(train_set, 'labels', []), dtype=np.int64)
    if labels_np.size == 0 or len(np.unique(labels_np)) <= 1:
        return DataLoader(train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collate_to_1hw)
    counts = np.bincount(labels_np, minlength=N_CLASSES).astype(np.float64)
    counts[counts == 0] = np.inf
    per_class_w = 1.0 / counts
    sample_w = per_class_w[labels_np]
    sample_w = sample_w * (len(sample_w) / sample_w.sum())
    from torch.utils.data import WeightedRandomSampler
    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_w, dtype=torch.double),
        num_samples=len(sample_w), replacement=True
    )
    return DataLoader(train_set, batch_size=args.batch_size, sampler=sampler, shuffle=False, collate_fn=collate_to_1hw)

@torch.no_grad()
def eval_global_pooled(model, device, fpr_target=0.01):
    model.eval()
    y_true_list, y_score_list = [], []
    for d in range(args.n_devices):
        test_set = dataset_cicids(device=d, test=True, dataset_loc=args.dataset_dir,
                                  partition_mode='random_multi', n_devices=args.n_devices,
                                  alpha=0.3, seed=42, binary=True, quiet=True)
        loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_to_1hw)
        for X, y in loader:
            X = X.to(device=device, dtype=torch.float)
            logits = model(X)
            probs1 = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
            y_score_list.append(probs1)
            y_true_list.append(y.numpy())
    if not y_true_list:
        return float('nan'), float('nan'), float('nan')
    y_true = np.concatenate(y_true_list)
    y_score = np.concatenate(y_score_list)
    if len(np.unique(y_true)) < 2:
        return float('nan'), float('nan'), float('nan')
    roc_auc = float(roc_auc_score(y_true, y_score))
    pr_auc  = float(average_precision_score(y_true, y_score))
    fpr, tpr, _ = roc_curve(y_true, y_score)
    mask = (fpr <= fpr_target + 1e-12)
    tpr_at = float(tpr[mask].max()) if mask.any() else 0.0
    return roc_auc, pr_auc, tpr_at

# ---------- 统计每端训练集大小（长度权重） ----------
dataset_len = np.zeros(args.n_devices, dtype=np.int64)
for d in range(args.n_devices):
    tr = dataset_cicids(device=d, train=True, dataset_loc=args.dataset_dir,
                        partition_mode='random_multi', n_devices=args.n_devices,
                        alpha=0.3, seed=42, binary=True, quiet=True)
    dataset_len[d] = len(tr)

# ---------- 全局模型 ----------
global_model = build_model().to(device)
global_model = materialize_lazy(global_model)

# ---------- 早停/最佳 ----------
best_tpr = -1.0
best_round = 0
best_path = os.path.join(args.weight_path, args.best_ckpt_name)
no_improve = 0

# ---------- s_k 的 EMA 历史 ----------
s_ema_prev = np.full(args.n_devices, np.nan, dtype='float64')

# ===================== 训练轮次 =====================
for rnd in range(1, args.n_rounds + 1):
    # λ 退火：若warmup后启用CAW则使用线性退火；warmup轮使用FedAvg
    warmup = (rnd <= args.caw_warmup_rounds)
    if warmup:
        lambda_cur = args.lambda_start  # 这轮用不到，但保持打印一致
    else:
        # 线性插值：从 (warmup+1) 到 n_rounds
        span = max(1, args.n_rounds - args.caw_warmup_rounds)
        step = min(span, max(1, rnd - args.caw_warmup_rounds))
        t = (step - 1) / (span - 1) if span > 1 else 1.0
        lambda_cur = float(args.lambda_start + (args.lambda_end - args.lambda_start) * t)

    print(f"========== Round {rnd} ==========")
    print(f"[CAW] eps={args.ldp_epsilon}, clip={args.score_clip}, eta={args.s_eta}, lambda={lambda_cur:.3f}")

    accs = np.zeros(args.n_devices, dtype=np.float64)
    precs = np.zeros_like(accs); recs = np.zeros_like(accs); f1s = np.zeros_like(accs)

    state_dicts, noisy_scores = [], []
    neutral_flags = np.zeros(args.n_devices, dtype=bool)  # 记录哪些端因正类不足回退了C_diff

    for k in range(args.n_devices):
        # 数据
        train_set = dataset_cicids(device=k, train=True,  dataset_loc=args.dataset_dir,
                                   partition_mode='random_multi', n_devices=args.n_devices,
                                   alpha=0.3, seed=42, binary=True, quiet=True)
        val_set   = dataset_cicids(device=k, val=True,    dataset_loc=args.dataset_dir,
                                   partition_mode='random_multi', n_devices=args.n_devices,
                                   alpha=0.3, seed=42, binary=True, quiet=True)
        test_set  = dataset_cicids(device=k, test=True,   dataset_loc=args.dataset_dir,
                                   partition_mode='random_multi', n_devices=args.n_devices,
                                   alpha=0.3, seed=42, binary=True, quiet=True)

        train_loader = make_train_loader(train_set)
        val_loader   = DataLoader(val_set,  batch_size=args.batch_size, shuffle=False, collate_fn=collate_to_1hw)
        test_loader  = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_to_1hw)

        # 本地模型
        local_model = build_model()
        local_model.load_state_dict(global_model.state_dict())
        local_model = materialize_lazy(local_model)

        # 类平衡权重（Class-Balanced）
        labels_np = np.asarray(getattr(train_set, 'labels', []), dtype=np.int64)
        counts = np.bincount(labels_np, minlength=N_CLASSES) if labels_np.size>0 else np.zeros(N_CLASSES, dtype=np.int64)
        beta = 0.999
        w = np.zeros(N_CLASSES, dtype=np.float32)
        for c in range(N_CLASSES):
            nc = int(counts[c]); w[c] = (1.0 - beta) / (1.0 - (beta ** max(nc,1))) if nc>0 else 0.0
        if w.sum()>0:
            m = w[w>0].mean(); w[w>0] = w[w>0] / (m + 1e-12)
        class_weight = torch.tensor(w, dtype=torch.float32, device=device)

        # 训练（进度条）
        _ = train_one_client(train_loader, val_loader, args.epochs, local_model, device,
                             lr=args.lr, wd=args.weight_decay, class_weight=class_weight, show_pbar=True)

        # 本端测试四项
        _, a, p, r, f = test(test_loader, local_model.to(device), device)
        accs[k], precs[k], recs[k], f1s[k] = a, p, r, f

        # ---------- s_k：CE_pos + 聚类困难度（带“正类不足回退”） ----------
        per_cls_loss, _ = compute_per_class_losses(local_model.to(device), val_loader, device)
        L_pos = float(per_cls_loss[1]) if 1 in per_cls_loss else float(args.s_floor)

        # val 正类计数（用于是否算C_diff）
        val_labels = np.asarray(getattr(val_set, 'labels', []), dtype=np.int64)
        pos_count = int((val_labels == 1).sum())

        if pos_count >= int(args.caw_min_pos_for_cluster):
            C_diff = float(compute_cluster_difficulty_from_loader(val_loader, max_k=8))
        else:
            C_diff = float(args.caw_neutral_cdiff)
            neutral_flags[k] = True

        s_k = args.s_eta * L_pos + (1.0 - args.s_eta) * C_diff
        s_k = float(np.clip(s_k, args.s_floor, args.score_clip))

        # ---------- 3) EMA 平滑 ----------
        if 0.0 <= args.caw_ema_alpha <= 1.0 and not np.isnan(s_ema_prev[k]):
            s_k = float(args.caw_ema_alpha * s_ema_prev[k] + (1.0 - args.caw_ema_alpha) * s_k)
        # 记录这轮的 s_k（未加噪版本）
        s_ema_prev[k] = s_k

        # ---------- LDP ----------
        if args.ldp_epsilon > 0:
            scale = float(args.score_clip) / float(args.ldp_epsilon)
            s_tilde = float(s_k + np.random.laplace(0.0, scale))
        else:
            s_tilde = float(s_k)

        # ---------- 2) 噪声后再裁剪 ----------
        if args.caw_after_noise_clip:
            s_tilde = float(np.clip(s_tilde, args.s_floor, args.score_clip))

        if args.debug_scores:
            print(f"[Dev {k}] pos={pos_count} CEpos={L_pos:.4f} Cdiff={C_diff:.4f} s={s_k:.4f} s~={s_tilde:.4f}")

        noisy_scores.append(s_tilde)
        state_dicts.append(local_model.cpu().state_dict())

    # 每轮仅打印四项（数组 + 均值）
    print("准确率：", accs, accs.mean())
    print("精确率：", precs, precs.mean())
    print("召回率：", recs, recs.mean())
    print("f1：",   f1s,   f1s.mean())

    # TB（只记录均值）
    tb.add_scalar('Mean/Accuracy',  accs.mean(), rnd)
    tb.add_scalar('Mean/Precision', precs.mean(), rnd)
    tb.add_scalar('Mean/Recall',    recs.mean(), rnd)
    tb.add_scalar('Mean/F1',        f1s.mean(), rnd)

    # ---------- 6) 方差门控：信号不可分或大面积回退 => 当轮用 FedAvg ----------
    ns = np.asarray(noisy_scores, dtype='float64')
    var_ns = float(np.var(ns))
    frac_neutral = float(neutral_flags.mean())
    variance_gate = (var_ns <= float(args.variance_gate_thresh)) or (frac_neutral >= float(args.variance_gate_min_active))

    # ---------- 聚合 ----------
    use_fedavg = warmup or (args.algo == 'FedAvg') or variance_gate
    if use_fedavg:
        if variance_gate:
            print("[Gate] CAW variance gate triggered -> fallback to FedAvg this round.")
        new_state = FedAvg(state_dicts, args.n_devices, dataset_len, device=device)
    else:
        robust_power = args.robust_cos_power if args.robust_enable else 0.0
        new_state = FedCAW_LDP(
            state_dicts, noisy_scores, args.n_devices,
            fallback_dataset_len=dataset_len, device=device,
            mix_len_lambda=float(lambda_cur),
            robust_cos_threshold=float(args.robust_cos_threshold),
            robust_cos_power=float(robust_power),
            ref_state_dict=global_model.state_dict()
        )
    global_model.load_state_dict(new_state)
    torch.save(global_model.state_dict(), os.path.join(args.weight_path, f'global_model_round{rnd}.pt'))

    # ---------- 全局评估（用于早停/最佳） ----------
    roc_auc, pr_auc, tpr_at = eval_global_pooled(global_model.to(device), device, fpr_target=args.fpr_target)
    tb.add_scalar('Global/ROC_AUC', roc_auc, rnd)
    tb.add_scalar('Global/PR_AUC',  pr_auc,  rnd)
    tb.add_scalar('Global/TPR_at_1pctFPR', tpr_at, rnd)

    improved = (tpr_at > best_tpr + 1e-6)
    if improved:
        best_tpr = tpr_at
        best_round = rnd
        no_improve = 0
        torch.save(global_model.state_dict(), os.path.join(args.weight_path, args.best_ckpt_name))
        print(f"[EarlyStop] New best at round {rnd}: TPR@FPR<=1%={tpr_at:.4f}")
    else:
        no_improve += 1
        if args.early_stop_on_tpr and no_improve >= args.early_patience:
            print(f"[EarlyStop] Stop at round {rnd}: no improvement for {args.early_patience} rounds. "
                  f"Best round = {best_round}, TPR@1% = {best_tpr:.4f}")
            break

# 末轮打印一次全局指标
if args.eval_global_once:
    roc_auc, pr_auc, tpr_at = eval_global_pooled(global_model.to(device), device, fpr_target=args.fpr_target)
    print(f"[Global] ROC-AUC={roc_auc:.4f}  PR-AUC={pr_auc:.4f}  TPR@FPR<=1%={tpr_at:.4f}")

if best_round > 0:
    print(f"[Best] round={best_round}  saved='{os.path.join(args.weight_path, args.best_ckpt_name)}'  TPR@FPR<=1%={best_tpr:.4f}")

print("Training finished.")
tb.close()
# ============================ end of main.py =========================
