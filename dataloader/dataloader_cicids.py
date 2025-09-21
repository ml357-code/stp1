# dataloader_cicids.py
import os, glob, pickle, shutil
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.utils import shuffle as sk_shuffle
from preprocessing import get_labels, text_to_int, data_scaler

EXPECTED_NUM_CLASSES = 5

# 建议在 main.py 用 --dataset_dir 传入你的 MachineLearningCVE 目录
CICIDS_DROP_COLS = {
    # 明显的标识/时间/IP 等非通用特征列（存在就丢弃）
    'flowid','flow id',
    'sourceip','srcip','dstip','destinationip',
    'sourceport','srcport','destinationport','dstport',
    'timestamp','simillarhttp'
}

class dataset_cicids(Dataset):
    def __init__(self, device, path='datasets/', dataset_loc='datasets/raw',
                 train=False, val=False, test=False,
                 bootstrap=False, synthetic=False, separate_nodes=False):
        self.device = device
        self.dataset_loc = dataset_loc
        self.separate_nodes = separate_nodes
        self.n_devices = 11 if separate_nodes else 5

        # 给缓存一个“版本”前缀，避免旧缓存污染
        base = os.path.join(path, 'v2_normal')
        if separate_nodes:
            base = os.path.join(path, 'v2_separate_nodes')
        os.makedirs(base, exist_ok=True)
        self.base = base
        self.mode = 'train' if train else ('val' if val else 'test')

        # 生成或读取缓存
        if not os.path.exists(self._ds_fp(self.device)):
            self._build_datasets()

        if not os.path.exists(self._split_fp(self.device, self.mode)):
            self._create_splits(self.device)

        a = self._load_split_with_self_heal(self.device, self.mode)
        self.data, self.labels, self.classes = a['dataset'], a['labels'], a['classes']

    # ---------- 路径 ----------
    def _dev_dir(self, dev): return os.path.join(self.base, f'device_{dev}')
    def _ds_fp(self, dev):   return os.path.join(self.base, f'dataset_{dev}.pkl')
    def _split_fp(self, dev, mode): return os.path.join(self._dev_dir(dev), f'dataset_{mode}.pkl')

    # ---------- 读取 & 清洗 ----------
    def _read_all_csvs(self):
        files = glob.glob(os.path.join(self.dataset_loc, '*.csv'))
        if not files:
            raise FileNotFoundError(f'No CSVs under: {self.dataset_loc}')
        dfs = []
        for f in files:
            df = pd.read_csv(f, low_memory=False)
            dfs.append(df)
        df = pd.concat(dfs, ignore_index=True)
        # 列名统一：去空格、小写
        df.columns = [c.strip() for c in df.columns]
        return df

    @staticmethod
    def _normalize_colnames(df: pd.DataFrame):
        # 小写 + 去空格 + 去斜杠/破折号，便于匹配/丢弃
        norm = {c: c.strip().lower().replace('/', '').replace('-', '').replace(' ', '') for c in df.columns}
        return df.rename(columns=norm), list(norm.values())

    def _find_label_col(self, df: pd.DataFrame) -> str:
        # 常见列名
        for name in ['label','attack','attacklabel','attackcategory','category','class','target']:
            if name in df.columns:
                return name
        # 内容兜底：找包含 BENIGN/攻击词的列
        keywords = ('benign','ddos','dos','portscan','web','patator','infiltration','bot','xss','sql','brute')
        for c in df.columns:
            s = df[c].astype(str).str.lower()
            if s.isin(keywords).any() or s.str.contains('|'.join(keywords), na=False).any():
                return c
        raise ValueError(f'Cannot find label column. Columns sample: {df.columns[:12]}')

    def _clean_numeric(self, X: pd.DataFrame) -> pd.DataFrame:
        # 1) 先把字符串 "Infinity"/"NaN"/"nan" 变成真正的 NaN
        X = X.replace([np.inf, -np.inf, 'Infinity', 'infinity', 'NaN', 'nan', 'INF', 'inf'], np.nan)
        # 2) 尝试把能转数值的列全部变为浮点
        for col in X.columns:
            if X[col].dtype == 'object':
                X[col] = pd.to_numeric(X[col], errors='ignore')
        # 3) 再次替换无法转的 object：做 LabelEncoder（极少数情况下）
        obj_cols = [c for c in X.columns if X[c].dtype == 'object']
        if obj_cols:
            X[obj_cols] = text_to_int(X[obj_cols])
        # 4) NaN 填 0
        X = X.fillna(0)
        return X

    def _clean_dataset(self, df: pd.DataFrame):
        # 列名归一
        df, normcols = self._normalize_colnames(df)
        # 定位标签列
        label_col = self._find_label_col(df)

        # 丢弃明显无用或标识的列
        drop_cols = [c for c in df.columns if c in CICIDS_DROP_COLS]
        # 丢弃像 "flowid" 这种归一后名字匹配到的列
        drop_cols += [c for c in df.columns
                      if c.strip().lower().replace('/','').replace('-','').replace(' ','') in CICIDS_DROP_COLS]
        drop_cols = list(set(drop_cols) - {label_col})
        X = df.drop(columns=drop_cols + [label_col])
        y_raw = df[label_col].astype(str).values

        # 规范数值
        X = self._clean_numeric(X)
        # 归一化到 [0,1]
        X = data_scaler(X)

        # 五类标签
        y = get_labels(y_raw)
        classes = ['Normal','Dos','U2R','R2L','Probing']
        return X, y, classes

    # ---------- 构建/切分 ----------
    def _build_datasets(self):
        df = self._read_all_csvs()
        X, y, classes = self._clean_dataset(df)
        vals, counts = np.unique(y, return_counts=True)
        print("Label distribution (0..4=Normal,Dos,U2R,R2L,Probing):", dict(zip(vals, counts)))
        # 分设备策略（简单且常用）：设备0仅部分Normal；其余设备 = Normal + 某一攻击大类（CICIDS 有足量样本）
        attacks = [1,2,3,4]  # Dos,U2R,R2L,Probing
        for dev in range(self.n_devices):
            if dev == 0:
                idx = np.where(y == 0)[0]
                idx = sk_shuffle(idx, random_state=42)
                take = int(0.2 * len(idx))
                indices = idx[:take]
            else:
                cls = attacks[(dev-1) % len(attacks)]
                idx_n = np.where(y == 0)[0]
                idx_a = np.where(y == cls)[0]
                idx_n = sk_shuffle(idx_n, random_state=42)[:min(len(idx_n)//(self.n_devices-1), len(idx_n))]
                idx_a = sk_shuffle(idx_a, random_state=42)[:len(idx_n)]
                indices = np.concatenate([idx_n, idx_a])
            Xd = X.iloc[indices].reset_index(drop=True)
            yd = y[indices]
            with open(self._ds_fp(dev), 'wb') as f:
                pickle.dump({'dataset': Xd, 'labels': yd, 'classes': ['Normal','Dos','U2R','R2L','Probing']}, f)
            os.makedirs(self._dev_dir(dev), exist_ok=True)
            self._create_splits(dev)

    def _create_splits(self, dev):
        with open(self._ds_fp(dev), 'rb') as f:
            a = pickle.load(f)
        df, labels, classes = a['dataset'], np.asarray(a['labels'], dtype=np.int64), a['classes']
        ratios = {'train':0.8, 'val':0.1, 'test':0.1}
        idx = {k: [] for k in ratios}
        rng = 42 + dev
        for c in np.unique(labels):
            ic = np.where(labels == c)[0]
            ic = sk_shuffle(ic, random_state=rng)
            n = len(ic); n_tr = int(ratios['train']*n); n_val = int(ratios['val']*n)
            idx['train'].extend(ic[:n_tr]); idx['val'].extend(ic[n_tr:n_tr+n_val]); idx['test'].extend(ic[n_tr+n_val:])
        for m in ratios:
            part = df.iloc[idx[m]].reset_index(drop=True)
            lab  = labels[idx[m]]
            with open(self._split_fp(dev, m), 'wb') as f:
                pickle.dump({'dataset': part, 'labels': lab, 'classes': classes}, f)

    def _load_split_with_self_heal(self, dev, mode):
        fp = self._split_fp(dev, mode)
        with open(fp, 'rb') as f:
            a = pickle.load(f)
        lab = np.asarray(a['labels'])
        if lab.min() < 0 or lab.max() >= EXPECTED_NUM_CLASSES:
            print("[dataset_cicids] 标签越界，重建缓存...")
            shutil.rmtree(self.base, ignore_errors=True)
            os.makedirs(self.base, exist_ok=True)
            self._build_datasets()
            with open(fp, 'rb') as f2: a = pickle.load(f2)
            lab = np.asarray(a['labels'])
            if lab.min() < 0 or lab.max() >= EXPECTED_NUM_CLASSES:
                raise RuntimeError("标签仍越界，请检查原始 CSV 的标签内容。")
        return a

    # ---------- Dataset 接口 ----------
    def __len__(self): return len(self.labels)
    def __getitem__(self, idx):
        x = self.data.iloc[idx].to_numpy(dtype=np.float32)
        y = int(self.labels[idx])
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)
