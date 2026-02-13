from __future__ import annotations
from dataclasses import dataclass
import pandas as pd

@dataclass
class DataBundle:
    prices: pd.DataFrame        # MultiIndex [date, ticker]
    status: pd.DataFrame        # MultiIndex [date, ticker]
    basic: pd.DataFrame         # MultiIndex [date, ticker]
    fundamentals: pd.DataFrame  # MultiIndex [date, ticker] after asof-merge by ann_date

class DataProvider:
    def load(self, start: str, end: str) -> DataBundle:
        raise NotImplementedError
