import pandas as pd
import numpy as np

def _panel_to_wide(s: pd.Series) -> pd.DataFrame:
    return s.unstack("ticker")

def compute_factors(data):
    px = data.prices.copy()
    # 复权收盘
    px["close_adj"] = px["close"] * px["adj_factor"]

    close_adj = _panel_to_wide(px["close_adj"])
    ret1 = close_adj.pct_change()

    basic = data.basic
    funda = data.fundamentals

    # 因子：EP, BP, ROE, MOM_12_1, VOL_60
    # EP = net_profit_ttm / total_mktcap  -> 这里用 float_mktcap 近似（你有 total_mktcap 更好）
    float_mktcap = _panel_to_wide(basic["float_mktcap"])
    net_profit = _panel_to_wide(funda.get("net_profit_ttm"))
    equity = _panel_to_wide(funda.get("equity"))
    roe = _panel_to_wide(funda.get("roe_ttm"))

    EP = net_profit / float_mktcap
    BP = equity / float_mktcap
    ROE = roe

    # 动量 12-1：过去252日收益减去最近21日收益（近似）
    mom_12 = close_adj / close_adj.shift(252) - 1.0
    mom_1  = close_adj / close_adj.shift(21) - 1.0
    MOM_12_1 = mom_12 - mom_1

    VOL_60 = ret1.rolling(60).std()

    factors = {
        "EP": EP,
        "BP": BP,
        "ROE": ROE,
        "MOM_12_1": MOM_12_1,
        "VOL_60": VOL_60,
    }
    return factors, close_adj
