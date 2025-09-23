# dataloader_cicids.py
import os, json, glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# 关键字规则（先映射到5类，再合并为二分类）
DOS_KEYS   = {'dos','ddos','hulk','goldeneye','slowloris','slowhttptest','udpstorm','apache2'}
PROBE_KEYS = {'portscan','ipsweep','nmap','satan','probe','scan'}
R2L_KEYS   = {'ftp-patator','ssh-patator','brute force','bruteforce','web attack – brute force','web attack – xss','web attack – sql injection','xss','sql injection','sqlinjection','injection'}
U2R_KEYS   = {'heartbleed','infiltration'}
BENIGN_KEYS= {'benign','normal'}

_RAW_CACHE = {}  # dataset_dir -> {X,y}

def _find_csvs_recursive(root_dir):
    pats = [os.path.join(root_dir,'**','*.csv'),
            os.path.join(root_dir,'**','*.CSV'),
            os.path.join(root_dir,'**','*.csv.gz'),
            os.path.join(root_dir,'**','*.CSV.gz')]
    files = []
    for p in pats:
        files.extend(glob.glob(p, recursive=True))
    return sorted(list({os.path.abspath(x) for x in files}))

def _read_csv_robust(path):
    for enc in ['utf-8','latin1']:
        try:
            df = pd.read_csv(path, low_memory=False, on_bad_lines='skip', encoding=enc)
            return df
        except TypeError:
            try:
                df = pd.read_csv(path, low_memory=False, encoding=enc, error_bad_lines=False, warn_bad_lines=False)
                return df
            except Exception:
                pass
        except Exception:
            pass
    raise RuntimeError(f'Failed to read: {path}')

def load_all_csvs(dataset_loc, quiet=True):
    root = os.path.abspath(dataset_loc)
    if not os.path.isdir(root): raise FileNotFoundError(root)
    if root in _RAW_CACHE: return _RAW_CACHE[root]
    paths = _find_csvs_recursive(root)
    if not paths: raise RuntimeError('No CSV found.')
    dfs = []
    for p in paths:
        try:
            df = _read_csv_robust(p)
            if 'Label' not in df.columns:
                cand = [c for c in df.columns if c.strip().lower()=='label']
                if cand: df = df.rename(columns={cand[0]:'Label'})
            if 'Label' in df.columns: dfs.append(df)
        except Exception:
            if not quiet:
                print(f'[WARN] read_csv failed: {p}')
    if not dfs: raise RuntimeError('No valid CSVs loaded.')
    df = pd.concat(dfs, ignore_index=True)

    # 数值化 + 归一化
    for c in df.columns:
        if c=='Label': continue
        if not np.issubdtype(df[c].dtype, np.number):
            df[c] = pd.to_numeric(df[c], errors='coerce')
    df.replace([np.inf,-np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)
    nunique = df.nunique()
    keep = [c for c in df.columns if c=='Label' or nunique[c]>1]
    df = df[keep]
    feat_cols = [c for c in df.columns if c!='Label']
    if feat_cols:
        minv = df[feat_cols].min()
        maxv = df[feat_cols].max()
        span = (maxv - minv).replace(0,1.0)
        df[feat_cols] = (df[feat_cols]-minv)/span

    # 5 -> 二分类
    lab = df['Label'].astype(str).str.strip().str.lower().values
    y5 = np.empty(len(df), dtype=np.int64)
    for i,s in enumerate(lab):
        if any(k in s for k in BENIGN_KEYS): y5[i]=0
        elif any(k in s for k in DOS_KEYS):  y5[i]=1
        elif any(k in s for k in PROBE_KEYS):y5[i]=4
        elif any(k in s for k in R2L_KEYS):  y5[i]=3
        elif any(k in s for k in U2R_KEYS):  y5[i]=2
        elif 'bot' in s: y5[i]=3
        elif 'web attack' in s: y5[i]=3
        elif 'patator' in s: y5[i]=3
        else: y5[i]=0  # 兜底当作 Benign
    y = (y5 != 0).astype(np.int64)  # 0/1
    X = df[feat_cols].astype(np.float32).values
    _RAW_CACHE[root] = {'X':X, 'y':y}
    return _RAW_CACHE[root]

def _dirichlet_partition_allcover(y, n_devices=11, alpha=0.3, seed=42):
    rng = np.random.RandomState(seed)
    idx0 = np.where(y==0)[0].tolist()
    idx1 = np.where(y==1)[0].tolist()
    rng.shuffle(idx0); rng.shuffle(idx1)
    buckets = {str(d): [] for d in range(n_devices)}
    for cls_idx in [idx0, idx1]:
        w = rng.dirichlet(alpha*np.ones(n_devices))
        cuts = (np.cumsum(w)*len(cls_idx)).astype(int)
        starts = np.concatenate([[0], cuts[:-1]])
        for d in range(n_devices):
            part = cls_idx[starts[d]:cuts[d]]
            buckets[str(d)].extend(part)
    return buckets

def _split_8_1_1(indices, seed):
    rng = np.random.RandomState(seed)
    arr = np.array(indices, dtype=int); rng.shuffle(arr)
    n = len(arr); n_tr = int(0.8*n); n_va = int(0.1*n)
    return {'train':arr[:n_tr].tolist(), 'val':arr[n_tr:n_tr+n_va].tolist(), 'test':arr[n_tr+n_va:].tolist()}

def _repair_each_split_min2(y, split_idx_dict, min_per_class=10):
    # 确保每个 split 的正/负类都 >= min_per_class
    for split in ['train','val','test']:
        idx = split_idx_dict[split]
        ys  = y[idx] if len(idx)>0 else np.array([], dtype=int)
        for c in [0,1]:
            need = max(0, min_per_class - int(np.sum(ys==c)))
            if need>0:
                # 从其它 split 借，不够再少量重复
                others = []
                for sp2 in ['train','val','test']:
                    if sp2==split: continue
                    idx2 = split_idx_dict[sp2]
                    cand = [j for j in idx2 if y[j]==c]
                    take = cand[:need]; need -= len(take)
                    split_idx_dict[sp2] = [j for j in idx2 if j not in take]
                    others.extend(take)
                    if need<=0: break
                idx.extend(others)
                if need>0 and len(others)>0:
                    rep = np.random.RandomState(42).choice(others, size=need, replace=True).tolist()
                    idx.extend(rep)
        split_idx_dict[split] = idx

class dataset_cicids(Dataset):
    def __init__(self, device=0, train=False, val=False, test=False,
                 dataset_loc='MachineLearningCVE',
                 partition_mode='random_multi',
                 n_devices=11, alpha=0.3, seed=42, binary=True,
                 quiet=True):
        assert (train + val + test) == 1, 'one of train/val/test must be True'
        self.split = 'train' if train else ('val' if val else 'test')
        self.device_id = int(device)
        self.dataset_loc = os.path.abspath(dataset_loc)
        self.n_devices = n_devices
        self.alpha = alpha
        self.seed = seed
        self.quiet = quiet

        data = load_all_csvs(self.dataset_loc, quiet=quiet)
        X_all, y_all = data['X'], data['y']

        # 生成/读取分区方案（包含 train/val/test）
        plan_path = os.path.join(self.dataset_loc, f'partition_bin2_D{n_devices}_a{alpha}_s{seed}.json')
        if os.path.exists(plan_path):
            with open(plan_path,'r') as f: plan = json.load(f)
        else:
            buckets = _dirichlet_partition_allcover(y_all, n_devices=n_devices, alpha=alpha, seed=seed)
            splits = {}
            for d in range(n_devices):
                sdict = _split_8_1_1(buckets[str(d)], seed+13+d)
                _repair_each_split_min2(y_all, sdict, min_per_class=10)
                splits[str(d)] = sdict
            plan = {'splits':splits, 'meta':{'n_devices':n_devices,'alpha':alpha,'seed':seed}}
            with open(plan_path,'w') as f: json.dump(plan, f)

        idxs = plan['splits'][str(self.device_id)][self.split]
        self.X = torch.from_numpy(X_all[idxs])
        self.labels = y_all[idxs].tolist()

    def __len__(self): return len(self.labels)
    def __getitem__(self, i): return self.X[i], int(self.labels[i])
