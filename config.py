"""全局配置 — top-down-quant"""
from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).parent
ALPHA_SPACE_DIR = ROOT_DIR.parent / "alpha-space"
MACRO_STRATEGY_DIR = ROOT_DIR.parent / "macro-strategy"

_ZC_MYSQL_ENV_KEYS = frozenset({
    "ZC_MYSQL_HOST", "ZC_MYSQL_PORT", "ZC_MYSQL_USER",
    "ZC_MYSQL_PASSWORD", "ZC_MYSQL_DATABASE", "ZC_MYSQL_CONNECT_TIMEOUT",
})
_TUSHARE_ENV_KEYS = frozenset({"TUSHARE_TOKEN"})


def _load_dotenv(dotenv_path: Path, *, keys: frozenset[str] | None = None) -> None:
    if not dotenv_path.is_file():
        return
    try:
        raw = dotenv_path.read_text(encoding="utf-8")
    except OSError:
        return
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        key, _, val = s.partition("=")
        key, val = key.strip(), val.strip()
        if not key:
            continue
        if keys is not None and key not in keys:
            continue
        existing = os.environ.get(key)
        if existing is not None and str(existing).strip() != "":
            continue
        if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
            val = val[1:-1]
        os.environ[key] = val


_load_dotenv(ROOT_DIR / ".env")
_load_dotenv(MACRO_STRATEGY_DIR / ".env", keys=_ZC_MYSQL_ENV_KEYS)
_load_dotenv(MACRO_STRATEGY_DIR / ".env", keys=_TUSHARE_ENV_KEYS)

# ── API Keys ──────────────────────────────────────────────────────────────────
TUSHARE_TOKEN = (os.environ.get("TUSHARE_TOKEN", "") or "").strip()

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_CACHE_DIR = ROOT_DIR / "data" / "cache"
DATA_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Qlib data：直接复用 alpha-space 的同步结果，无需重新同步
QLIB_DATA_DIR = ALPHA_SPACE_DIR / "data" / "qlib_data"

# ── MySQL ─────────────────────────────────────────────────────────────────────
ZC_MYSQL_HOST = (os.environ.get("ZC_MYSQL_HOST", "mysql-3963324d0af0-public.rds.volces.com") or "").strip()
ZC_MYSQL_PORT = int(os.environ.get("ZC_MYSQL_PORT", "3306"))
ZC_MYSQL_USER = (os.environ.get("ZC_MYSQL_USER", "dbm") or "").strip()
ZC_MYSQL_PASSWORD = (os.environ.get("ZC_MYSQL_PASSWORD", "") or "").strip()
ZC_MYSQL_DATABASE = (os.environ.get("ZC_MYSQL_DATABASE", "structured_data") or "").strip()
ZC_MYSQL_CONNECT_TIMEOUT = max(1, int(os.environ.get("ZC_MYSQL_CONNECT_TIMEOUT", "15")))

# ── Benchmark ─────────────────────────────────────────────────────────────────
BENCHMARK_CODE = "000852.SH"   # 中证1000（策略主要对标）

# ── Trading costs ─────────────────────────────────────────────────────────────
DEFAULT_COMMISSION_RATE = 0.0003
DEFAULT_STAMP_TAX_RATE = 0.001
DEFAULT_SLIPPAGE = 0.001
DEFAULT_MIN_COMMISSION = 5.0
DEFAULT_INITIAL_CAPITAL = 5_000_000.0

# ── Tushare ───────────────────────────────────────────────────────────────────
TUSHARE_RATE_LIMIT_SLEEP = 0.4

# ── Universe ──────────────────────────────────────────────────────────────────
# 复用 alpha-space 的指数成分缓存路径
ALPHA_SPACE_CACHE = ALPHA_SPACE_DIR / "data" / "cache"

# ── Style factors ─────────────────────────────────────────────────────────────
STYLE_FACTOR_COLUMNS: tuple[str, ...] = (
    "size", "momentum", "growth", "liquidity", "volatility", "earning", "dividend",
)
# 高值有利的风格（+1）；其余为低值有利（-1）
STYLE_DIRECTION: dict[str, int] = {
    "size": -1, "momentum": 1, "growth": 1,
    "liquidity": 1, "volatility": -1, "earning": 1, "dividend": 1,
}

# 风格因子缓存（直接指向 alpha-space 的同步结果）
STOCK_MF_A_PARQUET = ALPHA_SPACE_CACHE / "stock_mf_a.parquet"
STOCK_MF_A_META = ALPHA_SPACE_CACHE / "stock_mf_a_meta.json"
STOCK_MF_SYNC_CHUNK_DAYS = 10
STOCK_MF_SYNC_MAX_CONCURRENCY = 1
STOCK_MF_SYNC_SLEEP_SEC = 0.5

# ── Industry ──────────────────────────────────────────────────────────────────
SW_INDICATOR_L1_PARQUET = ALPHA_SPACE_CACHE / "sw_indicator_l1.parquet"
SW_INDICATOR_L1_META = ALPHA_SPACE_CACHE / "sw_indicator_l1_meta.json"
SW_SYNC_CHUNK_DAYS = 10
SW_SYNC_SLEEP_SEC = 0.5
SW_L1_STOCK_MAP_PARQUET = ALPHA_SPACE_CACHE / "sw_l1_stock_map.parquet"
CITICS_INDUSTRY_MAP_PARQUET = ALPHA_SPACE_CACHE / "citics_industry_map.parquet"
CITICS_INDUSTRY_META = ALPHA_SPACE_CACHE / "citics_industry_meta.json"

# ── Index constituents ────────────────────────────────────────────────────────
INFORMED_TRADING_UNIVERSE_KEYS: tuple[str, ...] = ("hs300", "zz500", "zz1000")

# ── Alpha360 / ML ─────────────────────────────────────────────────────────────
ALPHA360_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    f"alpha360_{cat.lower()}{i}"
    for cat in ["CLOSE", "OPEN", "HIGH", "LOW", "VWAP", "VOLUME"]
    for i in range(59, -1, -1)
)
# 直接复用 alpha-space 的已训练模型
ALPHA_SPACE_MODELS_DIR = ALPHA_SPACE_DIR / "data" / "cache" / "mf_models"
MF_ML_MODELS_DIR = DATA_CACHE_DIR / "mf_models"
MF_ML_MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ── Layer weights (可被参数寻优覆盖) ─────────────────────────────────────────
L2_WEIGHT_TREND = 0.40      # 行业趋势
L2_WEIGHT_CAPACITY = 0.30   # 产能信号
L2_WEIGHT_STYLE_MATCH = 0.30  # 风格匹配

L3_WEIGHT_ALPHA360 = 0.40   # Alpha360 预测
L3_WEIGHT_STYLE = 0.20      # 风格匹配
L3_WEIGHT_FUNDAMENTAL = 0.20  # 基本面
L3_WEIGHT_TECHNICAL = 0.20  # 技术面

# ── Top-K / Top-N defaults ────────────────────────────────────────────────────
L1_TOP_K_STYLES = 3         # 选取强势风格数
L2_TOP_K_INDUSTRIES = 6     # 选取行业数
L3_TOP_N_STOCKS = 30        # 总持仓数

# ── Misc ──────────────────────────────────────────────────────────────────────
MIN_MARKET_CAP_YUAN = 5_000_000_000  # 50亿最低市值过滤（元）
MIN_MARKET_CAP_WAN = MIN_MARKET_CAP_YUAN / 10_000  # 万元单位
RT_STOCK_RECORD_PARQUET = DATA_CACHE_DIR / "rt_stock_record.parquet"
RT_STOCK_RECORD_META = DATA_CACHE_DIR / "rt_stock_record_meta.json"
RT_STOCK_SYNC_CHUNK_DAYS = 30

# ── Qlib ─────────────────────────────────────────────────────────────────────
QLIB_META_PATH = DATA_CACHE_DIR / "qlib_meta.json"
QLIB_SYNC_SLEEP_SEC = 0.3

# ── SW 行业因子列 ─────────────────────────────────────────────────────────────
SW_CORE_INDUSTRY_FACTOR_COLUMNS: tuple[str, ...] = (
    "sw_rsi",
    "sw_return",
    "sw_volatility",
    "sw_beta",
    "sw_info_ratio",
)
MF_ML_FEATURE_COLUMNS: tuple[str, ...] = STYLE_FACTOR_COLUMNS + SW_CORE_INDUSTRY_FACTOR_COLUMNS
MF_ML_FEATURE_VERSION = "style+sw_l1_core"
MF_ML_MODEL_SUFFIX = "_sw"
