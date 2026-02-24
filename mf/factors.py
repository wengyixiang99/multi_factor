# 因子计算函数集合。
import pandas as pd
import numpy as np


def _panel_to_wide(s: pd.Series) -> pd.DataFrame:
    # 将 MultiIndex[date, ticker] 序列转成宽表（index=date, columns=ticker）。
    return s.unstack("ticker")


def compute_factors(data):
    # px: 行情面板副本。
    px = data.prices.copy()
    # close_adj: 复权收盘价。
    px["close_adj"] = px["close"] * px["adj_factor"]

    close_adj = _panel_to_wide(px["close_adj"])
    # ret1: 日收益率。
    ret1 = close_adj.pct_change()

    basic = data.basic
    funda = data.fundamentals

    # 估值/质量因子原始字段。
    float_mktcap = _panel_to_wide(basic["float_mktcap"])
    net_profit = _panel_to_wide(funda.get("net_profit_ttm"))
    equity = _panel_to_wide(funda.get("equity"))
    roe = _panel_to_wide(funda.get("roe_ttm"))

    # EP/BP/ROE: 估值与盈利质量因子。
    EP = net_profit / float_mktcap
    BP = equity / float_mktcap
    ROE = roe

    # MOM_12_1: 12-1 动量；VOL_60: 60 日波动率。
    mom_12 = close_adj / close_adj.shift(252) - 1.0
    mom_1 = close_adj / close_adj.shift(21) - 1.0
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
