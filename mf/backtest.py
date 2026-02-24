# 组合回测核心逻辑。
import pandas as pd
import numpy as np
from mf.universe import make_universe


def month_rebalance_dates(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    # dates: 全部交易日；返回每月第一个交易日作为调仓日。
    s = pd.Series(index=dates, data=1)
    first = s.groupby([dates.year, dates.month]).head(1).index
    return pd.DatetimeIndex(first)


def run_backtest(data, score: pd.DataFrame, close_adj: pd.DataFrame, cfg_bt: dict):
    # dates/rebal_dates: 全交易日与调仓日。
    dates = close_adj.index
    rebal_dates = month_rebalance_dates(dates)

    # top_n: 持仓股票数；cost_bps/stamp_sell: 交易成本参数。
    top_n = int(cfg_bt["top_n"])
    cost_bps = float(cfg_bt["cost_bps"]) / 1e4
    stamp_sell = float(cfg_bt.get("stamp_tax_bps_sell", 0.0)) / 1e4

    # w: 每日权重；nav: 每日净值。
    w = pd.DataFrame(0.0, index=dates, columns=close_adj.columns)
    nav = pd.Series(index=dates, dtype=float)
    nav.iloc[0] = 1.0

    # prev_w: 上一交易日实际持仓权重。
    prev_w = None

    for i, dt in enumerate(dates):
        if i == 0:
            prev_w = w.iloc[0].copy()
            continue

        # 调仓日：按当日分数选股并更新权重。
        if dt in rebal_dates:
            uni = make_universe(data, dt, cfg_bt)
            s = score.loc[dt, uni].dropna().sort_values(ascending=False)
            picks = s.head(top_n).index

            # new_w: 目标权重，先等权分配给入选股票。
            new_w = pd.Series(0.0, index=close_adj.columns)
            if len(picks) > 0:
                new_w.loc[picks] = 1.0 / len(picks)

            # st: 当日交易状态（涨跌停/停牌等）。
            st = data.status.loc[(dt, slice(None))]
            if "limit_up" in st.columns:
                limit_up = st["limit_up"].reindex(close_adj.columns).fillna(0).astype(int)
                # inc: 计划增持部分；blocked: 涨停无法买入部分。
                inc = (new_w - prev_w).clip(lower=0)
                blocked = (limit_up == 1)
                inc[blocked] = 0.0
                tmp = prev_w + inc - (prev_w - new_w).clip(lower=0)
                tmp = tmp.clip(lower=0)
                total = tmp.sum()
                new_w = tmp / total if total > 1e-12 else tmp

            if "limit_down" in st.columns:
                limit_down = st["limit_down"].reindex(close_adj.columns).fillna(0).astype(int)
                # dec: 计划减持部分；blocked: 跌停无法卖出部分。
                dec = (prev_w - new_w).clip(lower=0)
                blocked = (limit_down == 1)
                dec[blocked] = 0.0
                tmp = prev_w - dec + (new_w - prev_w).clip(lower=0)
                tmp = tmp.clip(lower=0)
                total = tmp.sum()
                new_w = tmp / total if total > 1e-12 else tmp

            # turnover: 换手率；sell_turn: 卖出占比；tc: 单日交易成本。
            turnover = (new_w - prev_w).abs().sum()
            sell_turn = (prev_w - new_w).clip(lower=0).sum()
            tc = turnover * cost_bps + sell_turn * stamp_sell

            prev_w = new_w
            w.loc[dt] = new_w
            nav.iloc[i] = nav.iloc[i - 1] * (1 - tc)
        else:
            w.loc[dt] = prev_w

        # r: 各股票当日收益；port_r: 组合当日收益（用昨日权重）。
        r = close_adj.loc[dt] / close_adj.loc[dates[i - 1]] - 1.0
        port_r = (w.loc[dates[i - 1]] * r).sum()
        nav.iloc[i] = nav.iloc[i] * (1 + port_r) if not pd.isna(nav.iloc[i]) else nav.iloc[i - 1] * (1 + port_r)

    return nav, w
