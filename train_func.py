# train_func.py
import torch
import torch.nn as nn
from torch.nn import functional as F
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

def train_model(data_load, test_data_loader, epochs, optimizer, criterion, model, tmp=False, diff=False,
                device=torch.device("cpu")):
    training_loss, training_accuracy, testing_loss, testing_accuracy = [], [], [], []
    training_precision, training_recall, training_f1 = [], [], []
    testing_precision, testing_recall, testing_f1 = [], [], []
    tloss_previous = 10

    model.train()
    model.to(device)

    for _ in range(epochs):
        model.train()
        pred_cf, y_train = [], []
        csamp, closs = 0, 0

        for data, labels in tqdm(data_load):
            data = data.to(device=device, dtype=torch.float)
            labels = labels.to(device=device, dtype=torch.long)
            y_train.extend(labels.cpu().numpy())
            optimizer.zero_grad()
            preds = model(data)
            _, pred = torch.max(preds, dim=1)
            pred_cf.extend(pred.cpu().numpy())
            csamp += pred.eq(labels).sum().item()
            loss = criterion(preds, labels)
            closs += loss.item()
            loss.backward()
            optimizer.step()

        tloss, tacc, predictions_cf, y_test, test_precision, test_recall, test_f1 = test(
            test_data_loader, criterion, model, device, tmp, diff)

        if tloss < tloss_previous:
            cf_test = confusion_matrix(y_test, predictions_cf)
            cf_train = confusion_matrix(y_train, pred_cf)
        tloss_previous = tloss

        testing_accuracy.append(tacc)
        training_accuracy.append(csamp / len(data_load.dataset))
        testing_loss.append(tloss)
        training_loss.append(closs / max(1,len(data_load)))

        train_precision = precision_score(y_train, pred_cf, average='weighted', zero_division=1)
        train_recall    = recall_score(y_train, pred_cf, average='weighted', zero_division=1)
        train_f1        = f1_score(y_train, pred_cf, average='weighted', zero_division=1)
        training_precision.append(train_precision)
        training_recall.append(train_recall)
        training_f1.append(train_f1)

        testing_precision.append(test_precision)
        testing_recall.append(test_recall)
        testing_f1.append(test_f1)

    history = {
        'training_loss': training_loss,
        'training_accuracy': training_accuracy,
        'validation_loss': testing_loss,
        'validation_accuracy': testing_accuracy,
        'training_precision': training_precision,
        'training_recall': training_recall,
        'training_f1': training_f1,
        'validation_precision': testing_precision,
        'validation_recall': testing_recall,
        'validation_f1': testing_f1,
        'cf_test': cf_test, 'cf_train': cf_train
    }
    return history

def test(data_load, criterion, model, device, tmp, diff):
    predictions_cf, y_test = [], []
    model.eval()
    csamp, closs = 0, 0
    with torch.no_grad():
        for data, labels in tqdm(data_load):
            y_test.extend(labels.cpu().numpy())
            data = data.to(device=device, dtype=torch.float)
            labels = labels.to(device=device, dtype=torch.long)
            preds = model(data)
            _, pred = torch.max(preds, dim=1)
            predictions_cf.extend(pred.cpu().numpy())
            csamp += pred.eq(labels).sum().item()
            loss = criterion(preds, labels)
            closs += loss.item()

    avg_loss = closs / max(1,len(data_load))
    acc = csamp / len(data_load.dataset)

    # 计算测试集精确率/召回率/F1
    test_precision = precision_score(y_test, predictions_cf, average='weighted', zero_division=1)
    test_recall    = recall_score(y_test, predictions_cf, average='weighted', zero_division=1)
    test_f1        = f1_score(y_test, predictions_cf, average='weighted', zero_division=1)
    return avg_loss, acc, predictions_cf, y_test, test_precision, test_recall, test_f1

# 新增：用于 LDP-FedCAW 本地计算每类损失
def compute_per_class_losses(model, val_loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction='none')
    losses_per_class = {}
    counts_per_class = {}
    with torch.no_grad():
        for X, y in val_loader:
            X = X.to(device=device, dtype=torch.float)
            y = y.to(device=device, dtype=torch.long)
            logits = model(X)
            losses = criterion(logits, y)  # (B,)
            for li, yi in zip(losses.cpu().numpy(), y.cpu().numpy()):
                c = int(yi)
                counts_per_class[c] = counts_per_class.get(c, 0) + 1
                losses_per_class[c] = losses_per_class.get(c, 0.0) + float(li)
    for c in losses_per_class.keys():
        losses_per_class[c] /= max(1, counts_per_class[c])
    return losses_per_class, counts_per_class
