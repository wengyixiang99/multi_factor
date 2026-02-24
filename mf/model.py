# 多因子打分组合模型。
import pandas as pd
import numpy as np


def combine_equal_weight(factors_z: dict) -> pd.DataFrame:
    # factors_z: 已标准化的因子字典（name -> DataFrame）。
    names = list(factors_z.keys())
    # stack: 各因子等权平均后的总分。
    stack = sum(factors_z[n] for n in names) / max(len(names), 1)
    return stack
