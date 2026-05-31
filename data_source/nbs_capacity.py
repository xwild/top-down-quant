"""国家统计局分行业产能利用率数据模块。

数据来源：国家统计局官网，季度发布（季末后约 15-20 天）。
覆盖约 15 个主要工业行业，数据格式为季度快报文本页面。

提供：
  - 爬取并解析 NBS 产能利用率页面 HTML
  - 缓存到 data/cache/nbs_capacity.parquet（宽表，行=季度，列=行业）
  - PIT 查询接口（严格 publish_date ≤ query_date，防前向偏差）
  - CITIC 研报行业 → NBS 行业的映射及聚合
"""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

# ── 已知发布页面（publish_date: YYYYMMDD, quarter: YYYYQN, url）─────────────
KNOWN_RELEASES: list[tuple[str, str, str]] = [
    ("20230117", "2022Q4", "https://www.stats.gov.cn/xxgk/sjfb/zxfb2020/202301/t20230117_1896179.html"),
    ("20230418", "2023Q1", "https://www.stats.gov.cn/xxgk/sjfb/zxfb2020/202304/t20230418_1933849.html"),
    ("20230718", "2023Q2", "https://www.stats.gov.cn/xxgk/sjfb/zxfb2020/202307/t20230718_1941070.html"),
    ("20231019", "2023Q3", "https://www.stats.gov.cn/xxgk/sjfb/zxfb2020/202310/t20231019_1944651.html"),
    ("20240117", "2023Q4", "https://www.stats.gov.cn/xxgk/sjfb/zxfb2020/202401/t20240117_1946519.html"),
    ("20240416", "2024Q1", "https://www.stats.gov.cn/xxgk/sjfb/zxfb2020/202404/t20240416_1949547.html"),
    ("20240715", "2024Q2", "https://www.stats.gov.cn/sj/zxfb/202407/t20240715_1953791.html"),
    ("20241018", "2024Q3", "https://www.stats.gov.cn/sj/zxfb/202410/t20241018_1956777.html"),
    ("20250117", "2024Q4", "https://www.stats.gov.cn/xxgk/sjfb/zxfb2020/202501/t20250117_1958324.html"),
    ("20250416", "2025Q1", "https://www.stats.gov.cn/zwfwck/sjfb/202504/t20250416_1959314.html"),
    ("20250715", "2025Q2", "https://www.stats.gov.cn/sj/zxfb/202507/t20250715_1960404.html"),
    ("20251020", "2025Q3", "https://www.stats.gov.cn/xxgk/sjfb/zxfb2020/202510/t20251020_1961598.html"),
    ("20260119", "2025Q4", "https://www.stats.gov.cn/xxgk/sjfb/zxfb2020/202601/t20260119_1962320.html"),
    ("20260416", "2026Q1", "https://www.stats.gov.cn/sj/zxfb/202604/t20260416_1963322.html"),
]

# NBS 各行业名称（匹配顺序很重要：较长名称需放在较短名称前面，防短名称先匹配）
NBS_INDUSTRIES: list[str] = [
    "计算机、通信和其他电子设备制造业",
    "化学原料和化学制品制造业",
    "黑色金属冶炼和压延加工业",
    "有色金属冶炼和压延加工业",
    "电气机械和器材制造业",
    "电力、热力、燃气及水生产和供应业",
    "煤炭开采和洗选业",
    "石油和天然气开采业",
    "食品制造业",
    "纺织业",
    "医药制造业",
    "化学纤维制造业",
    "非金属矿物制品业",
    "通用设备制造业",
    "专用设备制造业",
    "汽车制造业",
    "采矿业",
    "制造业",
]

# CITIC 研报行业名 → NBS 行业名列表（一对多时取均值）
CITIC_TO_NBS: dict[str, list[str]] = {
    "有色金属":     ["有色金属冶炼和压延加工业"],
    "电子元器件":   ["计算机、通信和其他电子设备制造业"],
    "电子硬件":     ["计算机、通信和其他电子设备制造业"],
    "半导体":       ["计算机、通信和其他电子设备制造业"],
    "通信设备":     ["计算机、通信和其他电子设备制造业"],
    "电力电器设备": ["电气机械和器材制造业"],
    "机械":         ["通用设备制造业", "专用设备制造业"],
    "基础化工":     ["化学原料和化学制品制造业"],
    "国防军工":     ["专用设备制造业"],
    "发电及电网":   ["电力、热力、燃气及水生产和供应业"],
    "钢铁":         ["黑色金属冶炼和压延加工业"],
}


# ── HTML 爬取 & 解析 ──────────────────────────────────────────────────────────

def _fetch_html(url: str, timeout: int = 20, retries: int = 3) -> str:
    """GET 请求 NBS 页面，返回 HTML 字符串（带重试）。"""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        "Referer": "https://www.stats.gov.cn/",
    }
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            resp.encoding = "utf-8"
            if resp.status_code == 200:
                return resp.text
            logger.warning("HTTP %d for %s (attempt %d)", resp.status_code, url, attempt + 1)
        except requests.RequestException as exc:
            logger.warning("请求失败 %s: %s (attempt %d)", url, exc, attempt + 1)
        if attempt < retries - 1:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"无法获取页面（{retries} 次均失败）: {url}")


def _parse_html(html: str) -> dict[str, float]:
    """从 NBS 产能利用率页面 HTML 提取各行业数值（%）。

    NBS 页面的两种常见格式：
      格式 A：正文段落 "有色金属冶炼和压延加工业为75.8%，…"
      格式 B：正文段落 "有色金属冶炼和压延加工业75.8%"
      格式 C：表格 <td>75.8</td> 紧跟行业名所在行
    本函数优先用正则匹配格式 A/B。
    """
    # 去 HTML 标签，展开实体
    clean = re.sub(r"<[^>]+>", " ", html)
    clean = re.sub(r"&[a-z]+;", "", clean)
    clean = re.sub(r"\s+", " ", clean)

    result: dict[str, float] = {}
    for industry in NBS_INDUSTRIES:
        escaped = re.escape(industry)
        # 格式 A: "XX业为YY.Y%" / "XX业产能利用率为YY.Y%"
        m = re.search(escaped + r"[^%\d]{0,8}?(\d{2,3}(?:\.\d+)?)\s*%", clean)
        if m:
            try:
                result[industry] = float(m.group(1))
                continue
            except ValueError:
                pass
        # 格式 B: "XX业 YY.Y" (无%，紧随空白或逗号)
        m = re.search(escaped + r"\s*[，,]?\s*(\d{2,3}(?:\.\d+)?)\b", clean)
        if m:
            val = float(m.group(1))
            # 合理范围检验
            if 40.0 <= val <= 100.0:
                result[industry] = val

    return result


def fetch_release(publish_date: str, quarter: str, url: str) -> dict:
    """爬取单期发布，返回含 publish_date、quarter 及各行业值的字典。"""
    logger.info("爬取 NBS 产能利用率 %s (%s)", quarter, publish_date)
    html = _fetch_html(url)
    values = _parse_html(html)
    logger.info("  解析到 %d 个行业数据", len(values))
    rec: dict = {"publish_date": publish_date, "quarter": quarter}
    rec.update(values)
    return rec


# ── 缓存 ──────────────────────────────────────────────────────────────────────

def _cache_path() -> Path:
    from config import DATA_CACHE_DIR
    return DATA_CACHE_DIR / "nbs_capacity.parquet"


def load_capacity() -> pd.DataFrame:
    """从 parquet 缓存加载 NBS 产能利用率面板（宽表）。"""
    path = _cache_path()
    if not path.exists():
        logger.warning("NBS 缓存不存在: %s  请先运行 data_source/nbs_capacity.py 或 build_capacity_table()", path)
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df = df.sort_values("publish_date").reset_index(drop=True)
    return df


def save_capacity(df: pd.DataFrame) -> None:
    path = _cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    logger.info("NBS 产能利用率已保存: %s (%d 期)", path, len(df))


def build_capacity_table(force: bool = False) -> pd.DataFrame:
    """爬取所有已知季度数据，构建宽表并缓存。

    Args:
        force: True = 强制重新抓取全部；False = 仅补充缺失季度

    Returns:
        DataFrame，列：publish_date, quarter, {industry_col1}, ...
    """
    path = _cache_path()

    existing_records: list[dict] = []
    existing_quarters: set[str] = set()
    if path.exists() and not force:
        existing_df = pd.read_parquet(path)
        existing_records = existing_df.to_dict("records")
        existing_quarters = set(existing_df["quarter"].astype(str).unique())

    releases_to_fetch = [
        (d, q, u) for d, q, u in KNOWN_RELEASES
        if force or q not in existing_quarters
    ]

    if not releases_to_fetch:
        logger.info("NBS 缓存已是最新，无需爬取")
        return pd.read_parquet(path)

    new_records: list[dict] = []
    for publish_date, quarter, url in releases_to_fetch:
        try:
            rec = fetch_release(publish_date, quarter, url)
            if len(rec) > 2:  # 有行业数据
                new_records.append(rec)
            else:
                logger.warning("  %s 解析结果为空，跳过（可能 URL 已失效）", quarter)
            time.sleep(1.0)
        except Exception as exc:
            logger.error("  %s 爬取失败: %s", quarter, exc)

    all_records = existing_records + new_records
    if not all_records:
        logger.error("未获取到任何 NBS 数据")
        return pd.DataFrame()

    df = pd.DataFrame(all_records)
    df["publish_date"] = df["publish_date"].astype(str)
    df = df.drop_duplicates(subset=["quarter"]).sort_values("publish_date").reset_index(drop=True)
    save_capacity(df)
    return df


# ── PIT 查询 ──────────────────────────────────────────────────────────────────

def get_capacity_on_date(
    date_int: int,
    capacity_df: pd.DataFrame | None = None,
) -> pd.Series | None:
    """PIT 查询：取 publish_date ≤ date_int 的最新季度各行业产能利用率（%）。

    Args:
        date_int:    查询日期，格式 YYYYMMDD 整数
        capacity_df: 若为 None 则自动从缓存加载

    Returns:
        pd.Series，index=NBS 行业名，dtype=float；无数据返回 None
    """
    if capacity_df is None:
        capacity_df = load_capacity()
    if capacity_df is None or capacity_df.empty:
        return None

    available = capacity_df[capacity_df["publish_date"].astype(int) <= date_int]
    if available.empty:
        return None

    latest_row = available.iloc[-1]
    industry_cols = [c for c in latest_row.index if c not in ("publish_date", "quarter")]
    return latest_row[industry_cols].astype(float)


def get_capacity_qoq(
    date_int: int,
    capacity_df: pd.DataFrame | None = None,
) -> pd.Series | None:
    """PIT 查询：最新季度 vs 上一季度的 QoQ 环比变动（百分点）。正值=上升。"""
    if capacity_df is None:
        capacity_df = load_capacity()
    if capacity_df is None or capacity_df.empty:
        return None

    available = capacity_df[capacity_df["publish_date"].astype(int) <= date_int]
    if len(available) < 2:
        return None

    latest = available.iloc[-1]
    prev = available.iloc[-2]
    industry_cols = [c for c in latest.index if c not in ("publish_date", "quarter")]
    try:
        qoq = latest[industry_cols].astype(float) - prev[industry_cols].astype(float)
        return qoq
    except Exception:
        return None


def get_capacity_yoy(
    date_int: int,
    capacity_df: pd.DataFrame | None = None,
) -> pd.Series | None:
    """PIT 查询：最新季度 vs 同季度上年的 YoY 同比变动（百分点）。

    例：2026Q1 vs 2025Q1；若无同季度上年数据则返回 None。
    正值=同比改善（消除季节性影响）。
    """
    if capacity_df is None:
        capacity_df = load_capacity()
    if capacity_df is None or capacity_df.empty:
        return None

    available = capacity_df[capacity_df["publish_date"].astype(int) <= date_int]
    if available.empty:
        return None

    latest = available.iloc[-1]
    latest_quarter = str(latest["quarter"])  # e.g. "2026Q1"

    # 提取年份和季度编号
    try:
        year = int(latest_quarter[:4])
        qnum = latest_quarter[4:]  # "Q1" / "Q2" etc.
    except (ValueError, IndexError):
        return None

    # 查找同季度上年
    same_q_prev_year = f"{year - 1}{qnum}"
    prev_year_rows = available[available["quarter"] == same_q_prev_year]
    if prev_year_rows.empty:
        return None

    prev_year_row = prev_year_rows.iloc[-1]
    industry_cols = [c for c in latest.index if c not in ("publish_date", "quarter")]
    try:
        yoy = latest[industry_cols].astype(float) - prev_year_row[industry_cols].astype(float)
        return yoy
    except Exception:
        return None


def get_citic_capacity_yoy(
    citic_name: str,
    date_int: int,
    capacity_df: pd.DataFrame | None = None,
) -> tuple[float | None, float | None]:
    """查询 CITIC 行业的产能利用率（level, yoy_change）。

    与 get_citic_capacity 类似，但返回 YoY 而非 QoQ 变动。
    """
    nbs_names = CITIC_TO_NBS.get(citic_name)
    if not nbs_names:
        return None, None

    if capacity_df is None:
        capacity_df = load_capacity()

    level_ser = get_capacity_on_date(date_int, capacity_df)
    yoy_ser = get_capacity_yoy(date_int, capacity_df)

    levels, yoys = [], []
    for nbs_name in nbs_names:
        if level_ser is not None and nbs_name in level_ser.index:
            v = level_ser.get(nbs_name)
            if v is not None and pd.notna(v):
                levels.append(float(v))
        if yoy_ser is not None and nbs_name in yoy_ser.index:
            v = yoy_ser.get(nbs_name)
            if v is not None and pd.notna(v):
                yoys.append(float(v))

    level = sum(levels) / len(levels) if levels else None
    yoy = sum(yoys) / len(yoys) if yoys else None
    return level, yoy


def get_citic_capacity(
    citic_name: str,
    date_int: int,
    capacity_df: pd.DataFrame | None = None,
) -> tuple[float | None, float | None]:
    """查询 CITIC 行业的产能利用率（level, qoq_change）。

    Args:
        citic_name: CITIC 研报行业名（如 "有色金属"、"机械"）
        date_int:   查询日期 YYYYMMDD

    Returns:
        (level_pct, qoq_ppt)  其中 level 单位 %，qoq 单位百分点；
        若无映射或数据则返回 (None, None)
    """
    nbs_names = CITIC_TO_NBS.get(citic_name)
    if not nbs_names:
        return None, None

    if capacity_df is None:
        capacity_df = load_capacity()

    level_ser = get_capacity_on_date(date_int, capacity_df)
    qoq_ser = get_capacity_qoq(date_int, capacity_df)

    levels, qoqs = [], []
    for nbs_name in nbs_names:
        if level_ser is not None and nbs_name in level_ser.index:
            v = level_ser.get(nbs_name)
            if v is not None and pd.notna(v):
                levels.append(float(v))
        if qoq_ser is not None and nbs_name in qoq_ser.index:
            v = qoq_ser.get(nbs_name)
            if v is not None and pd.notna(v):
                qoqs.append(float(v))

    level = sum(levels) / len(levels) if levels else None
    qoq = sum(qoqs) / len(qoqs) if qoqs else None
    return level, qoq


# ── CLI 入口（爬取并打印摘要）────────────────────────────────────────────────

def _print_summary(df: pd.DataFrame) -> None:
    key_cols = [
        c for c in [
            "有色金属冶炼和压延加工业",
            "计算机、通信和其他电子设备制造业",
            "电气机械和器材制造业",
            "通用设备制造业",
            "专用设备制造业",
            "化学原料和化学制品制造业",
            "电力、热力、燃气及水生产和供应业",
        ] if c in df.columns
    ]
    show = df[["quarter", "publish_date"] + key_cols].copy()
    abbr = {
        "有色金属冶炼和压延加工业": "有色金属",
        "计算机、通信和其他电子设备制造业": "计算机电子",
        "电气机械和器材制造业": "电气机械",
        "通用设备制造业": "通用设备",
        "专用设备制造业": "专用设备",
        "化学原料和化学制品制造业": "基础化工",
        "电力、热力、燃气及水生产和供应业": "发电电网",
    }
    show = show.rename(columns=abbr)
    print(show.to_string(index=False))


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    force_flag = "--force" in sys.argv
    capacity_df = build_capacity_table(force=force_flag)
    print(f"\n共 {len(capacity_df)} 期数据\n")
    _print_summary(capacity_df)
