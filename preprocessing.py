# preprocessing.py
import re
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

# ---------- 标签五类映射（CICIDS2017 适配） ----------
class Encode:
    def __init__(self):
        self.keys = ['Normal', 'Dos', 'U2R', 'R2L', 'Probing']
        self.patterns = {
            'Normal':  [r'\bbenign\b', r'\bnormal\b'],
            'Dos':     [r'\bddos\b', r'\bdos\b', r'hulk', r'slowloris', r'slowhttptest',
                        r'goldeneye', r'heartbleed', r'udpstorm', r'land', r'neptune',
                        r'pod', r'smurf', r'back', r'apache2', r'processtable', r'mailbomb'],
            'Probing': [r'portscan', r'ipsweep', r'portsweep', r'\bnmap\b', r'satan', r'saint', r'mscan'],
            'R2L':     [r'ftp[-_ ]?patator', r'ssh[-_ ]?patator',
                        r'web[-_ ]?attack', r'webattack', r'\bxss\b', r'sql', r'brute[-_ ]?force',
                        r'\bbot\b', r'guess[_-]?passwd', r'warez(client|master)', r'phf', r'multihop',
                        r'imap', r'snmp(get|guess)', r'named', r'sendmail', r'xlock', r'xsnoop', r'warez'],
            'U2R':     [r'infiltration', r'rootkit', r'buffer[_-]?overflow', r'loadmodule', r'\bperl\b',
                        r'httptunnel', r'\bps\b', r'xterm', r'sqlattack']
        }

    @staticmethod
    def _norm(s: str) -> str:
        s = str(s).lower().strip()
        s = s.replace('–', '-').replace('—', '-')  # 统一破折号
        return re.sub(r'\s+', ' ', s)

    def __call__(self, labels):
        out = np.zeros(len(labels), dtype=np.int64)
        for i, lab in enumerate(labels):
            t = self._norm(lab)
            matched = 'Normal'  # 未识别一律归为 Normal，避免崩溃
            for k in self.keys:
                if any(re.search(p, t) for p in self.patterns[k]):
                    matched = k; break
            out[i] = self.keys.index(matched)
        return out

def get_labels(labels):
    return Encode()(labels)

# ---------- 其余预处理 ----------
def text_to_int(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == 'object':
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
    return df

def data_scaler(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    scaler = MinMaxScaler()
    for col in df.columns:
        v = df[col].to_numpy().reshape(-1,1)
        df[col] = scaler.fit_transform(v)
    return df
