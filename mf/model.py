import pandas as pd
import numpy as np

def combine_equal_weight(factors_z: dict) -> pd.DataFrame:
    # 所有因子等权平均
    names = list(factors_z.keys())
    stack = sum(factors_z[n] for n in names) / max(len(names), 1)
    return stack
