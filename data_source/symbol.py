"""股票代码格式统一转换。

统一三处分散的 symbol 转换逻辑：
  - data_source/loader.py (_qlib_symbol_to_ts_code / _ts_code_to_qlib_symbol)
  - data_source/qlib_storage.py (ts_code_to_qlib_symbol / qlib_symbol_to_ts_code)
  - strategies/qlib_utils.py (qlib_to_ts / ts_to_qlib)
"""
from __future__ import annotations


def ts_to_qlib(ts_code: str) -> str:
    """Tushare 代码转 Qlib features 目录名（小写）。

    Examples:
        000001.SZ -> sz000001
        600519.SH -> sh600519
    """
    if "." not in ts_code:
        return ts_code
    code, market = ts_code.split(".", 1)
    return f"{market.lower()}{code}"


def qlib_to_ts(qlib_code: str) -> str:
    """Qlib 代码转 Tushare 代码。

    Examples:
        sz000001  -> 000001.SZ
        sh600519  -> 600519.SH
        SZ000001  -> 000001.SZ  （大写格式兼容）
        SH600519  -> 600519.SH
    """
    if "." in qlib_code:
        return qlib_code
    market = qlib_code[:2].upper()
    code = qlib_code[2:]
    return f"{code}.{market}"
