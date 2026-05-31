#!/usr/bin/env python3
"""sync_data.py — 数据同步入口。

同步以下数据（均优先使用 alpha-space 的已有缓存）：
  1. stock_multi_factor（风格因子）
  2. sw_indicator_l1（申万一级行业因子）
  3. sw_industry_mapping（申万成分）
  4. citics_industry_mapping（中信行业分类）

若 alpha-space 缓存可用则直接复用，不重复同步。
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("sync_data")


def check_alpha_space_cache() -> dict[str, bool]:
    """检查 alpha-space 缓存是否可用。"""
    from config import (
        STOCK_MF_A_PARQUET,
        SW_INDICATOR_L1_PARQUET,
        CITICS_INDUSTRY_MAP_PARQUET,
        SW_L1_STOCK_MAP_PARQUET,
    )
    return {
        "stock_mf": Path(STOCK_MF_A_PARQUET).exists(),
        "sw_indicator": Path(SW_INDICATOR_L1_PARQUET).exists(),
        "citics_map": Path(CITICS_INDUSTRY_MAP_PARQUET).exists(),
        "sw_map": Path(SW_L1_STOCK_MAP_PARQUET).exists(),
    }


def sync_stock_multi_factor(force: bool = False) -> None:
    import data_source.stock_multi_factor as smf

    meta = smf.load_meta()
    last_date = meta.get("last_record_date", 0)
    logger.info("stock_multi_factor: 最新日期=%s", last_date)

    if not force and smf.panel_ready():
        logger.info("stock_multi_factor: 缓存可用 (%d 行)，跳过同步", smf.load_panel_parquet().shape[0])
        return

    logger.info("开始同步 stock_multi_factor...")
    smf.sync_all()
    logger.info("stock_multi_factor 同步完成")


def sync_sw_indicator(force: bool = False) -> None:
    import data_source.sw_indicator_l1 as swi

    if not force and swi.panel_ready():
        logger.info("sw_indicator_l1: 缓存可用，跳过同步")
        return

    logger.info("开始同步 sw_indicator_l1...")
    swi.sync_all()
    logger.info("sw_indicator_l1 同步完成")


def sync_sw_mapping(force: bool = False) -> None:
    import data_source.sw_industry_mapping as swim

    if not force and swim.mapping_ready():
        logger.info("sw_industry_mapping: 缓存可用，跳过同步")
        return

    logger.info("开始同步申万行业成分...")
    df = swim.build_full_membership()
    swim.save_membership(df)
    logger.info("sw_industry_mapping 同步完成，%d 条", len(df))


def sync_citics_mapping(force: bool = False) -> None:
    import data_source.citics_industry_mapping as cim

    if not force and cim.mapping_ready():
        logger.info("citics_industry_mapping: 缓存可用，跳过同步")
        return

    logger.info("开始同步中信行业分类...")
    df = cim.build_full_membership()
    cim.save_membership(df)
    logger.info("citics_industry_mapping 同步完成，%d 条", len(df))


def main() -> None:
    p = argparse.ArgumentParser(description="Top-Down Quant Data Sync")
    p.add_argument("--force", action="store_true", help="强制重新同步（忽略缓存）")
    p.add_argument("--only", nargs="+", choices=["mf", "sw", "citics", "sw_map"],
                   help="仅同步指定数据源")
    args = p.parse_args()

    cache_status = check_alpha_space_cache()
    logger.info("alpha-space 缓存状态:")
    for k, v in cache_status.items():
        logger.info("  %-20s %s", k, "✓ 可用" if v else "✗ 不可用")

    only = set(args.only) if args.only else {"mf", "sw", "citics", "sw_map"}

    if "mf" in only:
        sync_stock_multi_factor(force=args.force)

    if "sw" in only:
        sync_sw_indicator(force=args.force)

    if "sw_map" in only:
        sync_sw_mapping(force=args.force)

    if "citics" in only:
        sync_citics_mapping(force=args.force)

    logger.info("=== 数据同步完成 ===")


if __name__ == "__main__":
    main()
