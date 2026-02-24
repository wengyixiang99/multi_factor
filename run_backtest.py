# 回测流程入口脚本。
import yaml
import pandas as pd

from mf.providers.csv_provider import CSVProvider
from mf.providers.parquet_provider import ParquetProvider
from mf.factors import compute_factors
from mf.preprocess import preprocess_factors
from mf.model import combine_equal_weight
from mf.backtest import run_backtest
from mf.report import perf_stats

def main():
    # 读取回测配置（数据、回测参数、模型参数）。
    cfg = yaml.safe_load(open("config.yaml", "r", encoding="utf-8"))
    data_cfg = cfg["data"]
    bt_cfg = cfg["backtest"]
    model_cfg = cfg["model"]

    # 按配置选择数据提供器并加载区间数据。
    provider = ParquetProvider(data_cfg["path"]) if data_cfg["format"] == "parquet" else CSVProvider(data_cfg["path"])
    data = provider.load(bt_cfg["start"], bt_cfg["end"])

    # 计算原始因子和复权收盘价。
    factors, close_adj = compute_factors(data)
    # 只取配置里的因子
    factors = {k: factors[k] for k in model_cfg["factors"]}

    # 因子标准化后等权合成总分。
    factors_z = preprocess_factors(factors, model_cfg["directions"])
    score = combine_equal_weight(factors_z)

    # 执行回测并输出绩效与结果文件。
    nav, weights = run_backtest(data, score, close_adj, bt_cfg)
    stats = perf_stats(nav)
    print("Performance:", stats)
    nav.to_csv("nav.csv")
    weights.to_parquet("weights.parquet")

if __name__ == "__main__":
    main()
