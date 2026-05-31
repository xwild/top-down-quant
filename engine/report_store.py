"""回测报告持久化模块

统一将各来源的回测结果（ML Paper / OHLC / engine 引擎）保存到：
  - results/reports.db  （SQLite 元数据）
  - results/*.html      （可选，由调用方传入已生成的文件名或内容）
"""
from __future__ import annotations

import logging
import sqlite3
import uuid
from dataclasses import dataclass, field, fields, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[1]
_RESULTS_DIR = _ROOT / "results"
_DB_PATH = _RESULTS_DIR / "reports.db"

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS reports (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    strategy_type   TEXT NOT NULL DEFAULT '',
    universe_key    TEXT NOT NULL DEFAULT '',
    model_kind      TEXT,
    mode            TEXT NOT NULL DEFAULT '',
    feature_version TEXT,
    start_date      TEXT NOT NULL DEFAULT '',
    end_date        TEXT NOT NULL DEFAULT '',
    n_days          INTEGER NOT NULL DEFAULT 0,
    annual_return   REAL NOT NULL DEFAULT 0,
    total_return    REAL NOT NULL DEFAULT 0,
    sharpe_ratio    REAL NOT NULL DEFAULT 0,
    max_drawdown    REAL NOT NULL DEFAULT 0,
    information_ratio REAL NOT NULL DEFAULT 0,
    html_path       TEXT,
    created_at      TEXT NOT NULL,
    description     TEXT NOT NULL DEFAULT ''
)
"""


@dataclass
class BacktestReportRecord:
    """标准化回测报告记录，与 SQLite reports 表字段一一对应。"""

    name: str
    strategy_type: str
    universe_key: str
    mode: str
    start_date: str
    end_date: str
    n_days: int
    annual_return: float
    total_return: float
    sharpe_ratio: float
    max_drawdown: float
    information_ratio: float
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    model_kind: str | None = None
    feature_version: str | None = None
    html_path: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ReportStore:
    """回测报告存储，封装 SQLite CRUD + HTML 文件关联。

    Args:
        db_path: SQLite 数据库路径，默认 results/reports.db。
        results_dir: HTML 文件所在目录，默认 results/。
    """

    def __init__(
        self,
        db_path: Path | str = _DB_PATH,
        results_dir: Path | str = _RESULTS_DIR,
    ):
        self.db_path = Path(db_path)
        self.results_dir = Path(results_dir)
        self._init_db()

    # ── 内部工具 ───────────────────────────────────────────────────────────────

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(_CREATE_TABLE)
            conn.commit()

    # ── 核心写入接口 ────────────────────────────────────────────────────────────

    def save(
        self,
        record: BacktestReportRecord,
        html_content: str | None = None,
    ) -> str:
        """将 record 写入 SQLite；若提供 html_content 则同时写文件。

        Returns:
            record.id
        """
        if html_content is not None and record.html_path:
            out = self.results_dir / record.html_path
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(html_content, encoding="utf-8")
            logger.debug("HTML 已写入: %s", out)

        col_names = [f.name for f in fields(BacktestReportRecord)]
        placeholders = ", ".join("?" for _ in col_names)
        cols_sql = ", ".join(col_names)
        values = [getattr(record, f.name) for f in fields(BacktestReportRecord)]

        with self._connect() as conn:
            conn.execute(
                f"INSERT OR REPLACE INTO reports ({cols_sql}) VALUES ({placeholders})",
                values,
            )
            conn.commit()
        logger.info("报告已保存: %s (%s)", record.name, record.id[:8])
        return record.id

    def save_from_summary(
        self,
        summary: dict[str, Any],
        *,
        html_path: str | None = None,
        strategy_type: str = "",
        feature_version: str | None = None,
        description: str = "",
    ) -> str | None:
        """从现有 summary dict（simulate_paper_portfolio / _build_nav_summary 的返回值）构建 record 并保存。

        summary 需含字段：mode, universe_key, model_kind, start_date, end_date, n_days,
        annual_return, total_return, sharpe_ratio, max_drawdown, information_ratio。

        Returns:
            保存的 record.id，若 summary 含 error 字段则跳过返回 None。
        """
        if summary.get("error"):
            logger.debug("跳过含 error 的 summary: %s", summary.get("error"))
            return None

        mode = str(summary.get("mode", ""))
        universe_key = str(summary.get("universe_key", ""))
        model_kind = summary.get("model_kind") or summary.get("model_name")
        universe_label = summary.get("universe_label", universe_key)

        if not strategy_type:
            if mode in ("paper",):
                strategy_type = "ml_paper"
            elif mode in ("ohlc",):
                strategy_type = "ml_ohlc"
            elif mode in ("baseline", "enhanced"):
                strategy_type = mode
            else:
                strategy_type = mode or "unknown"

        name_parts = [p for p in [universe_key, str(model_kind or ""), mode, feature_version] if p]
        name = "_".join(name_parts)

        record = BacktestReportRecord(
            name=name,
            strategy_type=strategy_type,
            universe_key=universe_key,
            model_kind=str(model_kind) if model_kind else None,
            mode=mode,
            feature_version=feature_version,
            start_date=str(summary.get("start_date", "")),
            end_date=str(summary.get("end_date", "")),
            n_days=int(summary.get("n_days", 0)),
            annual_return=float(summary.get("annual_return") or 0),
            total_return=float(summary.get("total_return") or 0),
            sharpe_ratio=float(summary.get("sharpe_ratio") or 0),
            max_drawdown=float(summary.get("max_drawdown") or 0),
            information_ratio=float(summary.get("information_ratio") or 0),
            html_path=html_path,
            description=description,
        )
        return self.save(record)

    def save_from_engine_result(
        self,
        result: Any,
        metrics: Any,
        *,
        strategy_type: str = "engine_ohlc",
        universe_key: str = "",
        html_path: str | None = None,
        description: str = "",
    ) -> str:
        """从 BacktestResult + MetricsReport 构建 record 并保存（供 server.py Web UI 使用）。"""
        nav_df = result.nav
        record = BacktestReportRecord(
            name=f"{result.strategy_name}_{universe_key or 'all'}",
            strategy_type=strategy_type,
            universe_key=universe_key or "all",
            model_kind=None,
            mode="ohlc",
            feature_version=None,
            start_date=nav_df.index[0].strftime("%Y-%m-%d") if not nav_df.empty else "",
            end_date=nav_df.index[-1].strftime("%Y-%m-%d") if not nav_df.empty else "",
            n_days=len(nav_df),
            annual_return=float(metrics.annual_return),
            total_return=float(metrics.total_return),
            sharpe_ratio=float(metrics.sharpe_ratio),
            max_drawdown=float(metrics.max_drawdown),
            information_ratio=float(metrics.information_ratio),
            html_path=html_path,
            description=description,
        )
        return self.save(record)

    # ── 查询接口 ────────────────────────────────────────────────────────────────

    def list_reports(
        self,
        strategy_type: str | None = None,
        universe_key: str | None = None,
        mode: str | None = None,
        search: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """列出报告，支持多条件过滤。"""
        conditions: list[str] = []
        params: list[Any] = []

        if strategy_type:
            conditions.append("strategy_type = ?")
            params.append(strategy_type)
        if universe_key:
            conditions.append("universe_key = ?")
            params.append(universe_key)
        if mode:
            conditions.append("mode = ?")
            params.append(mode)
        if search:
            conditions.append("(name LIKE ? OR description LIKE ?)")
            params.extend([f"%{search}%", f"%{search}%"])

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = f"SELECT * FROM reports {where} ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def get_report(self, report_id: str) -> dict[str, Any] | None:
        """按 id 查询单条报告。"""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
        return dict(row) if row else None

    def update_description(self, report_id: str, description: str) -> bool:
        """更新报告备注字段。Returns True if record was found and updated."""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE reports SET description = ? WHERE id = ?",
                (description, report_id),
            )
            conn.commit()
        return cur.rowcount > 0

    def delete_report(self, report_id: str) -> bool:
        """删除报告元数据（不删除 HTML 文件）。"""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM reports WHERE id = ?", (report_id,))
            conn.commit()
        return cur.rowcount > 0

    # ── 批量扫描 ────────────────────────────────────────────────────────────────

    def scan_and_upsert(self, results_dir: Path | str | None = None) -> int:
        """扫描 results/ 目录下已有 HTML 文件，将尚未入库的文件以最小元数据写入。

        文件名格式尝试推断：<universe>_<model>_<mode>*.html 等。
        已有 html_path 记录的文件会跳过（基于文件名去重）。

        Returns:
            新增入库的记录数。
        """
        scan_dir = Path(results_dir) if results_dir else self.results_dir
        html_files = sorted(scan_dir.glob("*.html"))
        if not html_files:
            return 0

        with self._connect() as conn:
            existing = {
                row[0]
                for row in conn.execute("SELECT html_path FROM reports WHERE html_path IS NOT NULL").fetchall()
            }

        inserted = 0
        for f in html_files:
            if f.name in existing:
                continue
            record = _infer_record_from_filename(f.name)
            self.save(record)
            inserted += 1

        logger.info("scan_and_upsert: 扫描 %d 个 HTML，新增 %d 条记录", len(html_files), inserted)
        return inserted

    def distinct_values(self, column: str) -> list[str]:
        """返回某列的去重值列表，用于前端下拉选项。"""
        allowed = {
            "strategy_type", "universe_key", "mode", "model_kind", "feature_version"
        }
        if column not in allowed:
            raise ValueError(f"不允许查询列: {column}")
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT DISTINCT {column} FROM reports WHERE {column} IS NOT NULL AND {column} != '' ORDER BY {column}"
            ).fetchall()
        return [r[0] for r in rows]


# ── 辅助函数 ───────────────────────────────────────────────────────────────────

_KNOWN_UNIVERSES = {"hs300", "zz500", "zz1000", "zz2000"}
_KNOWN_MODELS = {"lgbm_clf", "lgbm_reg", "logistic_clf", "ridge_reg"}
_KNOWN_MODES = {"paper", "ohlc", "baseline", "enhanced"}


def _infer_record_from_filename(filename: str) -> BacktestReportRecord:
    """从 HTML 文件名推断元数据，构建最小化 BacktestReportRecord。"""
    stem = filename.replace(".html", "").lower()
    parts = set(stem.replace("-", "_").split("_"))

    universe_key = next((u for u in _KNOWN_UNIVERSES if u in parts), "")
    model_kind = next((m for m in _KNOWN_MODELS if m in stem), None)
    mode = next((m for m in _KNOWN_MODES if m in parts), "")
    feature_version: str | None = None
    if "alpha360" in stem:
        feature_version = "alpha360"
    elif "style" in stem:
        feature_version = "style"

    if "paper" in stem or "ml" in stem:
        strategy_type = "ml_paper" if mode == "paper" else ("ml_ohlc" if mode == "ohlc" else "ml")
    elif "supertrend" in stem:
        strategy_type = "supertrend"
    elif "enhanced" in stem:
        strategy_type = "enhanced"
    elif "baseline" in stem:
        strategy_type = "baseline"
    else:
        strategy_type = "other"

    return BacktestReportRecord(
        name=stem,
        strategy_type=strategy_type,
        universe_key=universe_key,
        model_kind=model_kind,
        mode=mode,
        feature_version=feature_version,
        start_date="",
        end_date="",
        n_days=0,
        annual_return=0.0,
        total_return=0.0,
        sharpe_ratio=0.0,
        max_drawdown=0.0,
        information_ratio=0.0,
        html_path=filename,
        description="（从文件扫描导入）",
    )
