# main.py
import os, argparse, pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from torch.utils.tensorboard import SummaryWriter

from dataloader.dataloader_cicids import dataset_cicids, EXPECTED_NUM_CLASSES
from SEBlockmodel import seblockmodel
from train_func import train_model, test, compute_per_class_losses
from aggregation_algorithms import FedAvg, FedCAW_LDP

import warnings
warnings.filterwarnings("ignore", message="You are using `torch.load` with `weights_only=False`")

# ----------------- 参数 -----------------
parser = argparse.ArgumentParser(add_help=True)
parser.add_argument('--model', type=str, default='seblockmodel')
parser.add_argument('--n_classes', type=int, default=5)
parser.add_argument('--algo', type=str, default='FedCAW_LDP')  # FedAvg / FedCAW_LDP
parser.add_argument('--device', type=int, default=0)
parser.add_argument('--weight_path', type=str, default='weights/')
parser.add_argument('--tb_path', type=str, default='tensorboard/')
parser.add_argument('--cf', type=str, default='conf_matrix/')
parser.add_argument('--n_rounds', type=int, default=1)
parser.add_argument('--epochs', type=int, default=1)
parser.add_argument('--transferability', type=str, default='False')
parser.add_argument('--eps_score', type=float, default=1.0)
parser.add_argument('--score_clip_max', type=float, default=1.0)
parser.add_argument('--batch_size', type=int, default=512)

parser.add_argument('--dataset_dir', type=str, default='MachineLearningCVE',
                    help='包含原始 CSV 的目录（会读取该目录下所有 *.csv）')

args = parser.parse_args()

args.transferability = (args.transferability == 'True')
device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')

# ----------------- 目录 -----------------
for p in [args.weight_path, args.tb_path, args.cf]:
    os.makedirs(p, exist_ok=True)

tb = SummaryWriter(log_dir=args.tb_path)

# ----------------- 模型 -----------------
def build_model():
    return seblockmodel(n_classes=args.n_classes)

global_model = build_model()
torch.save(global_model.state_dict(), os.path.join(args.weight_path, 'global_model_weights.pt'))

# ----------------- 设备与数据长度 -----------------
n_devices = 11 if args.transferability else 5
dataset_len = np.zeros(n_devices, dtype=np.int64)
for i in range(n_devices):
    training_data = dataset_cicids(device=i, train=True, separate_nodes=args.transferability,
                                   dataset_loc=args.dataset_dir)
    dataset_len[i] = len(training_data.labels)

# ----------------- 标签范围快速体检（函数） -----------------
def _check_label_range(name, labels):
    lmin = int(np.min(labels))
    lmax = int(np.max(labels))
    if lmin < 0 or lmax >= args.n_classes:
        raise ValueError(
            f"[{name}] 标签越界：min={lmin}, max={lmax}, 但 n_classes={args.n_classes}。"
            "这通常是历史缓存与当前 5 类映射不一致造成。"
            "已在 dataloader 中做自动重建；若仍报错，请删除 datasets/v2_* 目录并重跑。"
        )

# ----------------- 训练循环 -----------------
for comm_round in range(args.n_rounds):
    print(f'********** Communication Round {comm_round+1} **********')

    state_dicts = []
    scores_list = np.zeros(n_devices, dtype=np.float64)

    losses = np.zeros(n_devices)
    accuracies = np.zeros(n_devices)
    precisions = np.zeros(n_devices)
    recalls = np.zeros(n_devices)
    f1_scores = np.zeros(n_devices)

    for dev in range(n_devices):
        print(f'.............Device {dev+1}.................')

        training_data = dataset_cicids(device=dev, train=True, separate_nodes=args.transferability,
                                       dataset_loc=args.dataset_dir)
        val_data = dataset_cicids(device=dev, val=True, separate_nodes=args.transferability,
                                  dataset_loc=args.dataset_dir)
        test_data = dataset_cicids(device=dev, test=True, separate_nodes=args.transferability,
                                   dataset_loc=args.dataset_dir)
        # === 训练前标签体检（避免 CUDA 断言） ===
        _check_label_range(f"train(dev={dev})", training_data.labels)
        _check_label_range(f"val(dev={dev})",   val_data.labels)
        _check_label_range(f"test(dev={dev})",  test_data.labels)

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

        train_loader = DataLoader(training_data, batch_size=args.batch_size, shuffle=True,
                                  collate_fn=collate_to_1hw)
        val_loader   = DataLoader(val_data,     batch_size=args.batch_size, shuffle=False,
                                  collate_fn=collate_to_1hw)
        test_loader  = DataLoader(test_data,    batch_size=args.batch_size, shuffle=False,
                                  collate_fn=collate_to_1hw)

        # 本地模型 = 全局
        device_model = build_model()
        sd = torch.load(os.path.join(args.weight_path, 'global_model_weights.pt'), map_location='cpu')
        device_model.load_state_dict(sd)
        device_model.to(device)

        optim_local = optim.Adam(device_model.parameters(), lr=1e-4, weight_decay=1e-2)
        criterion   = nn.CrossEntropyLoss()

        # 本地训练
        history = train_model(train_loader, val_loader, args.epochs, optim_local, criterion, device_model,
                              tmp=False, diff=False, device=device)

        # ===== LDP-FedCAW：本地 s_k -> 加噪 =====
        losses_per_class, counts_per_class = compute_per_class_losses(device_model, val_loader, device)
        total_cnt = sum(counts_per_class.values()) + 1e-9
        minority_classes = [c for c in range(args.n_classes) if c != 0]
        s_k = 0.0
        for c in minority_classes:
            Lkc = float(losses_per_class.get(c, 0.0))
            nkc = float(counts_per_class.get(c, 0))
            ratio = nkc / total_cnt
            s_k += ratio * Lkc
        s_k = max(0.0, min(args.score_clip_max, s_k))
        scale = args.score_clip_max / max(1e-12, args.eps_score)
        noisy_s = s_k + np.random.laplace(0.0, scale)
        scores_list[dev] = float(noisy_s)

        # TensorBoard（训练/验证）
        tb.add_scalar(f'Device {dev}: Training accuracy',
                      sum(history["training_accuracy"]) / len(history["training_accuracy"]), comm_round)
        tb.add_scalar(f'Device {dev}: Training loss',
                      sum(history["training_loss"]) / len(history["training_loss"]), comm_round)
        tb.add_scalar(f'Device {dev}: Validation accuracy',
                      sum(history["validation_accuracy"]) / len(history["validation_accuracy"]), comm_round)
        tb.add_scalar(f'Device {dev}: Validation loss',
                      sum(history["validation_loss"]) / len(history["validation_loss"]), comm_round)

        tb.add_scalar(f'Device {dev}: Training precision',
                      sum(history["training_precision"]) / len(history["training_precision"]), comm_round)
        tb.add_scalar(f'Device {dev}: Training recall',
                      sum(history["training_recall"]) / len(history["training_recall"]), comm_round)
        tb.add_scalar(f'Device {dev}: Training F1 score',
                      sum(history["training_f1"]) / len(history["training_f1"]), comm_round)

        tb.add_scalar(f'Device {dev}: Validation precision',
                      sum(history["validation_precision"]) / len(history["validation_precision"]), comm_round)
        tb.add_scalar(f'Device {dev}: Validation recall',
                      sum(history["validation_recall"]) / len(history["validation_recall"]), comm_round)
        tb.add_scalar(f'Device {dev}: Validation F1 score',
                      sum(history["validation_f1"]) / len(history["validation_f1"]), comm_round)

        # 单设备测试
        testing_loss, testing_accuracy, _, _, testing_precision, testing_recall, testing_f1 = \
            test(test_loader, criterion, device_model, device, tmp=False, diff=False)

        tb.add_scalar(f'Device {dev}: Testing accuracy', testing_accuracy, comm_round)
        tb.add_scalar(f'Device {dev}: Testing loss', testing_loss, comm_round)
        tb.add_scalar(f'Device {dev}: Testing precision', testing_precision, comm_round)
        tb.add_scalar(f'Device {dev}: Testing recall', testing_recall, comm_round)
        tb.add_scalar(f'Device {dev}: Testing F1 score', testing_f1, comm_round)

        accuracies[dev] = testing_accuracy
        losses[dev]     = testing_loss
        precisions[dev] = testing_precision
        recalls[dev]    = testing_recall
        f1_scores[dev]  = testing_f1

        # （可选）偶数轮保存混淆矩阵（省略，与之前相同逻辑）

        state_dicts.append(device_model.state_dict())

    # ---------- 轮次结果打印（你要求的四行） ----------
    """
    输出设备测试准确率及其平均值
    accuracies.mean() 计算了所有设备测试准确率的平均值。
    """
    print("准确率：", accuracies, accuracies.mean())
    print("精确率：", precisions, precisions.mean())
    print("召回率：", recalls, recalls.mean())
    print("f1：", f1_scores, f1_scores.mean())

    # ---------- 聚合 ----------
    if args.algo == 'FedAvg':
        agg_sd = FedAvg(state_dicts, n_devices, dataset_len, device=device)
    else:
        agg_sd = FedCAW_LDP(state_dicts, scores_list, n_devices,
                            fallback_dataset_len=dataset_len, device=device)

    global_model.load_state_dict(agg_sd)
    torch.save(global_model.state_dict(), os.path.join(args.weight_path, f'global_model_weights_round{comm_round+1}.pt'))
    torch.save(global_model.state_dict(), os.path.join(args.weight_path, 'global_model_weights.pt'))

    # TensorBoard - 轮均值
    tb.add_scalar('Average Testing loss', losses.mean(), comm_round)
    tb.add_scalar('Average Testing accuracy', accuracies.mean(), comm_round)
    tb.add_scalar('Average Precision', precisions.mean(), comm_round)
    tb.add_scalar('Average Recall', recalls.mean(), comm_round)
    tb.add_scalar('Average F1 Score', f1_scores.mean(), comm_round)

tb.close()
print('Training finished.')
