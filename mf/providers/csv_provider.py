# CSV 数据源读取与对齐实现。
import os
import pandas as pd
from mf.provider import DataProvider, DataBundle


def _read_csv(path: str) -> pd.DataFrame:
    # path: CSV 文件路径。
    df = pd.read_csv(path)
    for c in ["date", "ann_date", "end_date", "list_date", "delist_date"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])
    return df


def _to_panel(df: pd.DataFrame, date_col="date") -> pd.DataFrame:
    # 转为 MultiIndex[date, ticker] 的面板格式。
    df = df.copy()
    df = df.set_index([date_col, "ticker"]).sort_index()
    return df


class CSVProvider(DataProvider):
    # root: CSV 数据目录路径。
    def __init__(self, root: str):
        self.root = root

    def load(self, start: str, end: str) -> DataBundle:
        # start_dt/end_dt: 回测起止日期。
        start_dt = pd.to_datetime(start)
        end_dt = pd.to_datetime(end)

        prices = _to_panel(_read_csv(os.path.join(self.root, "prices.csv")))
        status = _to_panel(_read_csv(os.path.join(self.root, "status.csv")))
        basic = _to_panel(_read_csv(os.path.join(self.root, "basic.csv")))
        funda_raw = _read_csv(os.path.join(self.root, "fundamentals.csv"))

        # funda_raw: 仅保留回测结束日前已披露的财务数据。
        funda_raw = funda_raw[(funda_raw["ann_date"] <= end_dt)]
        funda_raw = funda_raw.sort_values(["ticker", "ann_date"])

        # dates: 回测区间内交易日。
        dates = prices.index.get_level_values(0).unique()
        dates = dates[(dates >= start_dt) & (dates <= end_dt)]

        # aligned: 每只股票按公告日向后填充后，对齐到交易日。
        aligned = []
        for tkr, g in funda_raw.groupby("ticker", sort=False):
            g = g.sort_values("ann_date").set_index("ann_date")
            t_dates = dates
            g2 = g.reindex(g.index.union(t_dates)).sort_index().ffill()
            g2 = g2.loc[t_dates]
            g2 = g2.reset_index().rename(columns={"index": "date"})
            g2["ticker"] = tkr
            aligned.append(g2)

        fundamentals = pd.concat(aligned, ignore_index=True) if aligned else pd.DataFrame(columns=["date", "ticker"])
        fundamentals = _to_panel(fundamentals, date_col="date")

        # 裁剪到回测区间。
        prices = prices.loc[(slice(start_dt, end_dt), slice(None)), :]
        status = status.loc[(slice(start_dt, end_dt), slice(None)), :]
        basic = basic.loc[(slice(start_dt, end_dt), slice(None)), :]
        fundamentals = fundamentals.loc[(slice(start_dt, end_dt), slice(None)), :]

        return DataBundle(prices=prices, status=status, basic=basic, fundamentals=fundamentals)
