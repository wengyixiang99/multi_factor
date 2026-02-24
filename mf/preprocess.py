# 因子预处理函数集合。
import numpy as np
import pandas as pd


def winsorize(df: pd.DataFrame, p=0.01) -> pd.DataFrame:
    # df: 行为日期、列为股票的因子面板；p: 两端截尾比例。
    lo = df.quantile(p, axis=1)
    hi = df.quantile(1 - p, axis=1)
    return df.clip(lower=lo, upper=hi, axis=0)


def rank_zscore(df: pd.DataFrame) -> pd.DataFrame:
    # r: 横截面百分位排名，z: 每日横截面标准化分值。
    r = df.rank(axis=1, pct=True)
    z = (r - r.mean(axis=1).values.reshape(-1, 1)) / (r.std(axis=1).values.reshape(-1, 1) + 1e-12)
    return z


def preprocess_factors(factors: dict, directions: dict) -> dict:
    # factors: 原始因子字典；directions: 因子方向（1/-1）。
    out = {}
    for name, df in factors.items():
        d = df.copy()
        d = winsorize(d, p=0.01)
        d = rank_zscore(d)
        # sign: 方向调整系数。
        sign = directions.get(name, 1)
        out[name] = d * float(sign)
    return out
