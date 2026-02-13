import os
import pandas as pd
from mf.provider import DataProvider, DataBundle
from mf.providers.csv_provider import _to_panel  # 复用

class ParquetProvider(DataProvider):
    def __init__(self, root: str):
        self.root = root

    def load(self, start: str, end: str) -> DataBundle:
        start_dt = pd.to_datetime(start)
        end_dt = pd.to_datetime(end)

        def read(name):
            df = pd.read_parquet(os.path.join(self.root, f"{name}.parquet"))
            for c in ["date", "ann_date", "end_date", "list_date", "delist_date"]:
                if c in df.columns:
                    df[c] = pd.to_datetime(df[c])
            return df

        prices = _to_panel(read("prices"))
        status = _to_panel(read("status"))
        basic  = _to_panel(read("basic"))

        funda_raw = read("fundamentals")
        funda_raw = funda_raw[(funda_raw["ann_date"] <= end_dt)].sort_values(["ticker","ann_date"])

        dates = prices.index.get_level_values(0).unique()
        dates = dates[(dates >= start_dt) & (dates <= end_dt)]

        aligned = []
        for tkr, g in funda_raw.groupby("ticker", sort=False):
            g = g.sort_values("ann_date").set_index("ann_date")
            t_dates = dates
            g2 = g.reindex(g.index.union(t_dates)).sort_index().ffill()
            g2 = g2.loc[t_dates].reset_index().rename(columns={"index":"date"})
            g2["ticker"] = tkr
            aligned.append(g2)

        fundamentals = pd.concat(aligned, ignore_index=True) if aligned else pd.DataFrame(columns=["date","ticker"])
        fundamentals = _to_panel(fundamentals, date_col="date")

        prices = prices.loc[(slice(start_dt, end_dt), slice(None)), :]
        status = status.loc[(slice(start_dt, end_dt), slice(None)), :]
        basic  = basic.loc[(slice(start_dt, end_dt), slice(None)), :]
        fundamentals = fundamentals.loc[(slice(start_dt, end_dt), slice(None)), :]

        return DataBundle(prices=prices, status=status, basic=basic, fundamentals=fundamentals)
