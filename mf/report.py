import pandas as pd
import numpy as np

def perf_stats(nav: pd.Series):
    nav = nav.dropna()
    ret = nav.pct_change().dropna()
    ann = 252
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (ann/len(ret)) - 1
    vol = ret.std() * np.sqrt(ann)
    sharpe = (ret.mean() * ann) / (ret.std() * np.sqrt(ann) + 1e-12)
    dd = (nav / nav.cummax() - 1).min()
    return {"CAGR": cagr, "Vol": vol, "Sharpe": sharpe, "MaxDD": dd}

def top_holdings(weights, date, k=20):
    w = weights.loc[date].sort_values(ascending=False)
    return w.head(k)
