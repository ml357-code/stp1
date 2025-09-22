import os, argparse
import numpy as np
import torch
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.tensorboard import SummaryWriter  # 若不需要TB，可删
from dataloader.dataloader_cicids import dataset_cicids
from SEBlockmodel import seblockmodel
from train_func import train_one_client, test, compute_per_class_losses
from aggregation_algorithms import FedAvg, FedCAW_LDP

# ---------------- args ----------------
p = argparse.ArgumentParser()
p.add_argument('--dataset_dir', type=str, default='MachineLearningCVE')
p.add_argument('--n_devices', type=int, default=11)
p.add_argument('--algo', type=str, default='FedCAW_LDP', choices=['FedAvg','FedCAW_LDP'])
p.add_argument('--device', type=int, default=0)

p.add_argument('--n_rounds', type=int, default=5)
p.add_argument('--epochs', type=int, default=2)
p.add_argument('--batch_size', type=int, default=512)
p.add_argument('--lr', type=float, default=1e-3)
p.add_argument('--weight_decay', type=float, default=1e-2)

# FedCAW-LDP
p.add_argument('--ldp_epsilon', type=float, default=20.0)
p.add_argument('--score_clip', type=float, default=1.0)
p.add_argument('--s_floor', type=float, default=0.05)

# 分区
p.add_argument('--partition_mode', type=str, default='random_multi')
p.add_argument('--part_alpha', type=float, default=0.3)
p.add_argument('--seed', type=int, default=42)

# 输出控制
p.add_argument('--quiet_loader', type=str, default='True')   # dataloader 静默
p.add_argument('--tb_path', type=str, default='tensorboard/')
p.add_argument('--weight_path', type=str, default='weights/')
args = p.parse_args()

args.quiet_loader = (args.quiet_loader == 'True')
device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
os.makedirs(args.tb_path, exist_ok=True)
os.makedirs(args.weight_path, exist_ok=True)
tb = SummaryWriter(args.tb_path)  # 如不需要TB，删这一行和后面的 tb.add_scalar

N_CLASSES = 2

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

def materialize_lazy(model):
    # 用一个样本走一遍确保Lazy层初始化（若你的模型没有Lazy层，此函数安全无害）
    probe = dataset_cicids(device=0, train=True, dataset_loc=args.dataset_dir,
                           partition_mode=args.partition_mode, n_devices=args.n_devices,
                           alpha=args.part_alpha, seed=args.seed, binary=True, quiet=args.quiet_loader)
    x0 = probe[0][0].unsqueeze(0)
    H = 10; W = int(np.ceil(x0.numel() / H))
    pad = H*W - x0.numel()
    if pad > 0: x0 = torch.cat([x0, torch.zeros(1, pad)], dim=1)
    x0 = x0.view(1,1,H,W)
    model.eval()
    with torch.no_grad():
        _ = model(x0)
    model.train()
    return model

def make_train_loader(train_set):
    labels_np = np.asarray(getattr(train_set, 'labels', []), dtype=np.int64)
    if labels_np.size == 0 or len(np.unique(labels_np)) <= 1:
        return DataLoader(train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collate_to_1hw)
    counts = np.bincount(labels_np, minlength=N_CLASSES).astype(np.float64)
    counts[counts==0] = np.inf
    per_class_w = 1.0 / counts
    sample_w = per_class_w[labels_np]
    sample_w = sample_w * (len(sample_w) / sample_w.sum())
    from torch.utils.data import WeightedRandomSampler
    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_w, dtype=torch.double),
        num_samples=len(sample_w), replacement=True
    )
    return DataLoader(train_set, batch_size=args.batch_size, sampler=sampler, shuffle=False, collate_fn=collate_to_1hw)

# 统计每端训练集大小（聚合长度权重）
dataset_len = np.zeros(args.n_devices, dtype=np.int64)
for d in range(args.n_devices):
    tr = dataset_cicids(device=d, train=True, dataset_loc=args.dataset_dir,
                        partition_mode=args.partition_mode, n_devices=args.n_devices,
                        alpha=args.part_alpha, seed=args.seed, binary=True, quiet=args.quiet_loader)
    dataset_len[d] = len(tr)

# 初始化全局模型
global_model = materialize_lazy(build_model())
torch.save(global_model.state_dict(), os.path.join(args.weight_path, 'global_round0.pt'))

# =============== 联邦训练循环（只保留进度条 + 四指标） ===============
for rnd in range(1, args.n_rounds + 1):
    print(f'\n========== Round {rnd} ==========')
    state_dicts, noisy_scores = [], []
    accs = np.zeros(args.n_devices); precs = np.zeros(args.n_devices)
    recs = np.zeros(args.n_devices); f1s = np.zeros(args.n_devices)

    for k in range(args.n_devices):
        # 本端数据
        train_set = dataset_cicids(device=k, train=True, dataset_loc=args.dataset_dir,
                                   partition_mode=args.partition_mode, n_devices=args.n_devices,
                                   alpha=args.part_alpha, seed=args.seed, binary=True, quiet=args.quiet_loader)
        val_set   = dataset_cicids(device=k, val=True, dataset_loc=args.dataset_dir,
                                   partition_mode=args.partition_mode, n_devices=args.n_devices,
                                   alpha=args.part_alpha, seed=args.seed, binary=True, quiet=args.quiet_loader)
        test_set  = dataset_cicids(device=k, test=True, dataset_loc=args.dataset_dir,
                                   partition_mode=args.partition_mode, n_devices=args.n_devices,
                                   alpha=args.part_alpha, seed=args.seed, binary=True, quiet=args.quiet_loader)

        # DataLoader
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

        # s_k -> s_tilde（仅用于权重，不打印）
        per_cls_loss, _ = compute_per_class_losses(local_model.to(device), val_loader, device)
        if 1 in per_cls_loss:
            L_pos = float(per_cls_loss[1])
            s_k = max(0.0, min(float(args.score_clip), L_pos))
        else:
            s_k = float(max(0.0, args.s_floor))
        if args.ldp_epsilon > 0:
            scale = float(args.score_clip) / float(args.ldp_epsilon)
            s_tilde = float(s_k + np.random.laplace(0.0, scale))
        else:
            s_tilde = float(s_k)
        noisy_scores.append(s_tilde)
        state_dicts.append(local_model.cpu().state_dict())

    # 每轮仅打印四项（数组 + 均值）
    print("准确率：", accs, accs.mean())
    print("精确率：", precs, precs.mean())
    print("召回率：", recs, recs.mean())
    print("f1：",   f1s,   f1s.mean())

    # TensorBoard（只记录均值，如不需要TB可删掉这几行）
    tb.add_scalar('Mean/Accuracy', accs.mean(), rnd)
    tb.add_scalar('Mean/Precision', precs.mean(), rnd)
    tb.add_scalar('Mean/Recall', recs.mean(), rnd)
    tb.add_scalar('Mean/F1', f1s.mean(), rnd)

    # 聚合（dtype 安全）
    if args.algo == 'FedAvg':
        new_state = FedAvg(state_dicts, args.n_devices, dataset_len, device=device)
    else:
        new_state = FedCAW_LDP(state_dicts, noisy_scores, args.n_devices,
                               fallback_dataset_len=dataset_len, device=device,
                               mix_len_lambda=0.9, mix_len_beta=0.5)
    global_model.load_state_dict(new_state)
    torch.save(global_model.state_dict(), os.path.join(args.weight_path, f'global_model_round{rnd}.pt'))

print("Training finished.")
tb.close()
