# 股票池筛选逻辑。
import pandas as pd
import numpy as np


def make_universe(data, asof_date: pd.Timestamp, cfg) -> pd.Index:
    # idx: 指定交易日的横截面索引。
    idx = (asof_date, slice(None))

    st = data.status.loc[idx]
    basic = data.basic.loc[idx]
    prices = data.prices.loc[idx]

    # listed_ok: 上市天数是否达到最小要求。
    list_date = basic["list_date"]
    min_days = int(cfg["min_list_days"])
    listed_ok = (asof_date - list_date).dt.days >= min_days

    # liq_ok: 近 20 日平均成交额是否达标。
    amount = data.prices["amount"].unstack("ticker")
    if asof_date not in amount.index:
        return pd.Index([])
    w = amount.loc[:asof_date].tail(20).mean(axis=0)
    liq_ok = w >= float(cfg["min_avg_amount_20d"])

    # suspended_ok/st_ok: 停牌和 ST 过滤。
    suspended_ok = (st.get("is_suspended", 0) == 0)
    st_ok = (st.get("is_st", 0) == 0)

    # tickers: 当日可交易股票列表。
    tickers = prices.index

    # ok: 综合筛选条件。
    ok = listed_ok.reindex(tickers).fillna(False) \
         & liq_ok.reindex(tickers).fillna(False) \
         & suspended_ok.reindex(tickers).fillna(True) \
         & st_ok.reindex(tickers).fillna(True)

    return tickers[ok.values]
