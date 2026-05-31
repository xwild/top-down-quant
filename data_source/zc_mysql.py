"""zc-mysql-01：火山引擎 RDS MySQL 连接模块。

公网实例，凭据通过环境变量 / .env 配置（见 config.ZC_MYSQL_*）。
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import pandas as pd
import pymysql
from pymysql.cursors import DictCursor

from config import (
    ZC_MYSQL_CONNECT_TIMEOUT,
    ZC_MYSQL_DATABASE,
    ZC_MYSQL_HOST,
    ZC_MYSQL_PASSWORD,
    ZC_MYSQL_PORT,
    ZC_MYSQL_USER,
)

SOURCE_LABEL = "zc-mysql-01"


def connect(
    *,
    database: str | None = None,
    cursorclass: type | None = None,
    autocommit: bool = False,
) -> pymysql.connections.Connection:
    """打开 MySQL 连接；database 缺省用 ZC_MYSQL_DATABASE（可为空）。"""
    if not ZC_MYSQL_PASSWORD:
        raise RuntimeError(
            "ZC_MYSQL_PASSWORD 未配置，请在 .env 中设置 zc-mysql-01 数据库密码"
        )
    db = (database if database is not None else ZC_MYSQL_DATABASE) or None
    kwargs: dict[str, Any] = {
        "host": ZC_MYSQL_HOST,
        "port": ZC_MYSQL_PORT,
        "user": ZC_MYSQL_USER,
        "password": ZC_MYSQL_PASSWORD,
        "charset": "utf8mb4",
        "connect_timeout": ZC_MYSQL_CONNECT_TIMEOUT,
        "autocommit": autocommit,
    }
    if db:
        kwargs["database"] = db
    if cursorclass is not None:
        kwargs["cursorclass"] = cursorclass
    return pymysql.connect(**kwargs)


@contextmanager
def connection(
    *,
    database: str | None = None,
    autocommit: bool = False,
) -> Iterator[pymysql.connections.Connection]:
    """上下文管理器：自动关闭连接。"""
    conn = connect(database=database, autocommit=autocommit)
    try:
        yield conn
    finally:
        conn.close()


def ping() -> dict[str, Any]:
    """连通性检查，返回版本与可用库列表。"""
    with connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT VERSION()")
            version = cur.fetchone()[0]
            cur.execute("SHOW DATABASES")
            databases = [row[0] for row in cur.fetchall()]
    return {
        "source": SOURCE_LABEL,
        "host": ZC_MYSQL_HOST,
        "port": ZC_MYSQL_PORT,
        "user": ZC_MYSQL_USER,
        "version": version,
        "databases": databases,
        "note": f"数据来源: {SOURCE_LABEL} ({ZC_MYSQL_HOST})",
    }


def list_databases() -> list[str]:
    """列出实例上所有数据库名。"""
    with connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SHOW DATABASES")
            return [row[0] for row in cur.fetchall()]


def read_sql(
    sql: str,
    params: tuple | dict | list | None = None,
    *,
    database: str | None = None,
) -> pd.DataFrame:
    """执行 SELECT，返回 DataFrame。"""
    with connection(database=database) as conn:
        return pd.read_sql(sql, conn, params=params)


def fetch_all(
    sql: str,
    params: tuple | dict | list | None = None,
    *,
    database: str | None = None,
) -> list[dict[str, Any]]:
    """执行查询，返回 dict 行列表。"""
    with connection(database=database) as conn:
        with conn.cursor(DictCursor) as cur:
            cur.execute(sql, params)
            return list(cur.fetchall())


def execute(
    sql: str,
    params: tuple | dict | list | None = None,
    *,
    database: str | None = None,
    autocommit: bool = True,
) -> int:
    """执行 INSERT/UPDATE/DELETE，返回 affected rows。"""
    with connection(database=database, autocommit=autocommit) as conn:
        with conn.cursor() as cur:
            n = cur.execute(sql, params)
        if not autocommit:
            conn.commit()
        return int(n)
