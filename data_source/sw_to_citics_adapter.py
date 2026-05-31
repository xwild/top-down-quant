"""将申万 L1 行业数据转换为 CITICS-compatible 格式，供行业配置策略使用。

研报使用中信（CITICS）行业分类，本模块将申万 L1 成员表转换为相同接口，
以便在 CITICS 数据不可用时使用申万 L1 作为代理。

映射关系（研报 CITIC 名 → 申万 L1 名）：
  有色金属   → 有色金属   （完全对应）
  电子元器件 → 电子       （含半导体/电子硬件）
  电子硬件   → 电子
  半导体     → 电子
  电力电器设备→ 电力设备
  机械       → 机械设备
  通信设备   → 通信
  国防军工   → 国防军工   （完全对应）
  基础化工   → 基础化工   （完全对应）
  发电及电网 → 公用事业   （SW 含更广，粗略代理）
"""
from __future__ import annotations

import pandas as pd

# 研报 CITIC 名 → 申万 L1 名  （一对一 or 多对一）
CITIC_TO_SW_NAME: dict[str, str] = {
    # 精确对应
    "有色金属":     "有色金属",
    "国防军工":     "国防军工",
    "基础化工":     "基础化工",
    # 近似对应
    "电子元器件":   "电子",
    "电子硬件":     "电子",
    "半导体":       "电子",
    "电力电器设备": "电力设备",
    "机械":         "机械设备",
    "通信设备":     "通信",
    "发电及电网":   "公用事业",
    # 低配行业（可扩展）
    "建筑与工程":   "建筑装饰",
    "纺织服装":     "纺织服饰",
    "教育":         "社会服务",
    "轻工家居":     "轻工制造",
    "石油石化":     "石油石化",
    "旅游酒店餐饮": "社会服务",
    "环保及公用事业": "公用事业",
}

# 反向：申万 L1 名 → 所有对应 CITIC 名（用于构建别名表）
_SW_TO_CITIC_NAMES: dict[str, list[str]] = {}
for citic_name, sw_name in CITIC_TO_SW_NAME.items():
    _SW_TO_CITIC_NAMES.setdefault(sw_name, []).append(citic_name)


def build_citics_compatible_df(sw_membership: pd.DataFrame) -> pd.DataFrame:
    """将申万 L1 成员表转换为 CITICS 接口兼容的 DataFrame。

    输入（sw_l1_stock_map.parquet）：
        l1_code, ts_code, in_date, out_date, is_new, l1_name

    输出（与 citics_industry_map.parquet 接口一致）：
        ts_code, l1_code, l1_name, l2_code, l2_name, in_date, out_date

    每只股票的 l2_name 被设置为对应的 CITIC 研报名称，l2_code 与 l1_code 相同。
    若一个 SW L1 行业对应多个 CITIC 名，该股票会出现多行（l2_name 不同）。
    """
    if sw_membership.empty:
        return pd.DataFrame(
            columns=["ts_code", "l1_code", "l1_name", "l2_code", "l2_name", "in_date", "out_date"]
        )

    frames: list[pd.DataFrame] = []

    for sw_name, citic_names in _SW_TO_CITIC_NAMES.items():
        sub = sw_membership[sw_membership["l1_name"] == sw_name].copy()
        if sub.empty:
            continue
        for citic_name in citic_names:
            row = sub.copy()
            row["l2_code"] = row["l1_code"]
            row["l2_name"] = citic_name
            # 标准化列名
            row = row.rename(columns={"l1_code": "l1_code", "l1_name": "l1_name"})
            row = row[["ts_code", "l1_code", "l1_name", "l2_code", "l2_name", "in_date", "out_date"]].copy()
            frames.append(row)

    if not frames:
        return pd.DataFrame(
            columns=["ts_code", "l1_code", "l1_name", "l2_code", "l2_name", "in_date", "out_date"]
        )

    result = pd.concat(frames, ignore_index=True)
    result["in_date"] = pd.to_numeric(result["in_date"], errors="coerce").fillna(0).astype(int)
    # out_date: 保留 NaN 表示当前仍在
    result["out_date"] = pd.to_numeric(result["out_date"], errors="coerce")
    return result.drop_duplicates(subset=["ts_code", "l2_name", "in_date"])
