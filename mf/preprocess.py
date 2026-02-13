import numpy as np
import pandas as pd

def winsorize(df: pd.DataFrame, p=0.01) -> pd.DataFrame:
    lo = df.quantile(p, axis=1)
    hi = df.quantile(1-p, axis=1)
    return df.clip(lower=lo, upper=hi, axis=0)

def rank_zscore(df: pd.DataFrame) -> pd.DataFrame:
    # 横截面 rank -> 正态分位近似：用 (rank-0.5)/n 再 inverse normal
    # 这里用简单 zscore(rank) 近似，足够MVP
    r = df.rank(axis=1, pct=True)
    z = (r - r.mean(axis=1).values.reshape(-1,1)) / (r.std(axis=1).values.reshape(-1,1) + 1e-12)
    return z

def preprocess_factors(factors: dict, directions: dict) -> dict:
    out = {}
    for name, df in factors.items():
        d = df.copy()
        d = winsorize(d, p=0.01)
        d = rank_zscore(d)
        sign = directions.get(name, 1)
        out[name] = d * float(sign)
    return out
