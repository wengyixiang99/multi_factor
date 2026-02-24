# 绩效统计与持仓展示工具。
import pandas as pd
import numpy as np

def perf_stats(nav: pd.Series):
    # nav: 策略净值序列（索引为交易日）。
    nav = nav.dropna()
    # ret: 日收益率序列。
    ret = nav.pct_change().dropna()
    # ann: 年化交易日假设。
    ann = 252
    # cagr/vol/sharpe/dd: 常用绩效指标。
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (ann/len(ret)) - 1
    vol = ret.std() * np.sqrt(ann)
    sharpe = (ret.mean() * ann) / (ret.std() * np.sqrt(ann) + 1e-12)
    dd = (nav / nav.cummax() - 1).min()
    return {"CAGR": cagr, "Vol": vol, "Sharpe": sharpe, "MaxDD": dd}

def top_holdings(weights, date, k=20):
    # 取某日权重最高的前 k 个持仓。
    w = weights.loc[date].sort_values(ascending=False)
    return w.head(k)
