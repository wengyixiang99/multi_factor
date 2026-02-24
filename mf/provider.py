# 数据结构与提供器接口定义。
from __future__ import annotations
from dataclasses import dataclass
import pandas as pd


@dataclass
class DataBundle:
    # prices/status/basic/fundamentals: 统一使用 MultiIndex[date, ticker]。
    prices: pd.DataFrame
    status: pd.DataFrame
    basic: pd.DataFrame
    fundamentals: pd.DataFrame


class DataProvider:
    # load: 加载指定日期区间的数据，并返回 DataBundle。
    def load(self, start: str, end: str) -> DataBundle:
        raise NotImplementedError
