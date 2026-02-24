# Parquet 数据源读取与对齐实现。
import os
import pandas as pd
from mf.provider import DataProvider, DataBundle
from mf.providers.csv_provider import _to_panel  # 复用面板转换函数


class ParquetProvider(DataProvider):
    # root: 数据目录路径。
    def __init__(self, root: str):
        self.root = root

    def load(self, start: str, end: str) -> DataBundle:
        # start_dt/end_dt: 回测起止日期。
        start_dt = pd.to_datetime(start)
        end_dt = pd.to_datetime(end)

        def read(name):
            # name: 数据表名（不含扩展名）。
            df = pd.read_parquet(os.path.join(self.root, f"{name}.parquet"))
            for c in ["date", "ann_date", "end_date", "list_date", "delist_date"]:
                if c in df.columns:
                    df[c] = pd.to_datetime(df[c])
            return df

        prices = _to_panel(read("prices"))
        status = _to_panel(read("status"))
        basic = _to_panel(read("basic"))

        # funda_raw: 原始财务数据，先按公告日过滤并排序。
        funda_raw = read("fundamentals")
        funda_raw = funda_raw[(funda_raw["ann_date"] <= end_dt)].sort_values(["ticker", "ann_date"])

        # dates: 回测区间内交易日。
        dates = prices.index.get_level_values(0).unique()
        dates = dates[(dates >= start_dt) & (dates <= end_dt)]

        # aligned: 每只股票对齐后的财务记录。
        aligned = []
        for tkr, g in funda_raw.groupby("ticker", sort=False):
            g = g.sort_values("ann_date").set_index("ann_date")
            t_dates = dates
            g2 = g.reindex(g.index.union(t_dates)).sort_index().ffill()
            g2 = g2.loc[t_dates].reset_index().rename(columns={"index": "date"})
            g2["ticker"] = tkr
            aligned.append(g2)

        fundamentals = pd.concat(aligned, ignore_index=True) if aligned else pd.DataFrame(columns=["date", "ticker"])
        fundamentals = _to_panel(fundamentals, date_col="date")

        # 统一裁剪到回测区间。
        prices = prices.loc[(slice(start_dt, end_dt), slice(None)), :]
        status = status.loc[(slice(start_dt, end_dt), slice(None)), :]
        basic = basic.loc[(slice(start_dt, end_dt), slice(None)), :]
        fundamentals = fundamentals.loc[(slice(start_dt, end_dt), slice(None)), :]

        return DataBundle(prices=prices, status=status, basic=basic, fundamentals=fundamentals)
