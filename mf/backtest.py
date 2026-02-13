import pandas as pd
import numpy as np
from mf.universe import make_universe

def month_rebalance_dates(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    # 取每月第一个交易日
    s = pd.Series(index=dates, data=1)
    first = s.groupby([dates.year, dates.month]).head(1).index
    return pd.DatetimeIndex(first)

def run_backtest(data, score: pd.DataFrame, close_adj: pd.DataFrame, cfg_bt: dict):
    dates = close_adj.index
    rebal_dates = month_rebalance_dates(dates)

    top_n = int(cfg_bt["top_n"])
    cost_bps = float(cfg_bt["cost_bps"]) / 1e4
    stamp_sell = float(cfg_bt.get("stamp_tax_bps_sell", 0.0)) / 1e4

    w = pd.DataFrame(0.0, index=dates, columns=close_adj.columns)
    nav = pd.Series(index=dates, dtype=float)
    nav.iloc[0] = 1.0

    prev_w = None

    for i, dt in enumerate(dates):
        if i == 0:
            prev_w = w.iloc[0].copy()
            continue

        # 调仓日：用 dt 当日收盘信号，下一交易日开始持有（这里简化为当日生效）
        if dt in rebal_dates:
            uni = make_universe(data, dt, cfg_bt)
            s = score.loc[dt, uni].dropna().sort_values(ascending=False)
            picks = s.head(top_n).index

            new_w = pd.Series(0.0, index=close_adj.columns)
            if len(picks) > 0:
                new_w.loc[picks] = 1.0 / len(picks)

            # 处理不可买入（涨停）: status.limit_up==1 则买不了
            st = data.status.loc[(dt, slice(None))]
            if "limit_up" in st.columns:
                limit_up = st["limit_up"].reindex(close_adj.columns).fillna(0).astype(int)
                # 对新增买入部分做限制：如果 limit_up=1 且 new_w>prev_w，则把增量置0
                inc = (new_w - prev_w).clip(lower=0)
                blocked = (limit_up == 1)
                inc[blocked] = 0.0
                # 重新构造 new_w：prev_w + 可买入增量，再归一到 1（剩余当现金）
                tmp = prev_w + inc - (prev_w - new_w).clip(lower=0)  # 可卖部分先允许，跌停在卖出侧处理
                tmp = tmp.clip(lower=0)
                total = tmp.sum()
                new_w = tmp / total if total > 1e-12 else tmp

            # 处理不可卖出（跌停）：如果想减仓但 limit_down=1，则减不了
            if "limit_down" in st.columns:
                limit_down = st["limit_down"].reindex(close_adj.columns).fillna(0).astype(int)
                dec = (prev_w - new_w).clip(lower=0)
                blocked = (limit_down == 1)
                dec[blocked] = 0.0
                tmp = prev_w - dec + (new_w - prev_w).clip(lower=0)
                tmp = tmp.clip(lower=0)
                total = tmp.sum()
                new_w = tmp / total if total > 1e-12 else tmp

            # 交易成本：按换手 * cost
            turnover = (new_w - prev_w).abs().sum()
            # 卖出印花税按卖出金额近似：sum(dec) * stamp
            sell_turn = (prev_w - new_w).clip(lower=0).sum()
            tc = turnover * cost_bps + sell_turn * stamp_sell

            prev_w = new_w
            w.loc[dt] = new_w
            nav.iloc[i] = nav.iloc[i-1] * (1 - tc)
        else:
            w.loc[dt] = prev_w

        # 当日收益（持仓从上一日到当日）
        r = close_adj.loc[dt] / close_adj.loc[dates[i-1]] - 1.0
        port_r = (w.loc[dates[i-1]] * r).sum()  # 使用昨日权重
        nav.iloc[i] = nav.iloc[i] * (1 + port_r) if not pd.isna(nav.iloc[i]) else nav.iloc[i-1] * (1 + port_r)

    return nav, w
