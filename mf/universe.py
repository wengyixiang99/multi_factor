import pandas as pd
import numpy as np

def make_universe(data, asof_date: pd.Timestamp, cfg) -> pd.Index:
    # asof_date 行的截面
    idx = (asof_date, slice(None))

    st = data.status.loc[idx]
    basic = data.basic.loc[idx]
    prices = data.prices.loc[idx]

    # 上市天数
    list_date = basic["list_date"]
    min_days = int(cfg["min_list_days"])
    listed_ok = (asof_date - list_date).dt.days >= min_days

    # 流动性：近20日平均成交额
    # 从 prices.amount 取窗口
    amount = data.prices["amount"].unstack("ticker")
    if asof_date not in amount.index:
        return pd.Index([])
    w = amount.loc[:asof_date].tail(20).mean(axis=0)
    liq_ok = w >= float(cfg["min_avg_amount_20d"])

    # 交易状态
    suspended_ok = (st.get("is_suspended", 0) == 0)
    st_ok = (st.get("is_st", 0) == 0)

    # 综合
    tickers = prices.index.get_level_values(0)  # actually tickers after loc -> index is ticker
    # loc[idx] 后 index 是 ticker
    tickers = prices.index

    ok = listed_ok.reindex(tickers).fillna(False) \
         & liq_ok.reindex(tickers).fillna(False) \
         & suspended_ok.reindex(tickers).fillna(True) \
         & st_ok.reindex(tickers).fillna(True)

    return tickers[ok.values]
