#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
把 5D 稀疏张量:
    t s d p b value
聚合成 3D 稀疏张量:
    s d t value

规则:
    Y(s,d,t) = sum_{p,b} X(t,s,d,p,b)

特点:
- 直接读取 .gz，不需要手动解压
- 输入按二进制逐行读取，自动处理 utf-8 / latin1 编码问题
- 自动跳过空行、注释行、异常行
- 用 SQLite 落盘聚合，适合大文件
- 输出支持 .tns 或 .tns.gz
"""

from __future__ import annotations

import argparse
import codecs
import gzip
import os
import sqlite3
import sys
import tempfile
from typing import Iterable, Iterator, List, Tuple

Record3D = Tuple[int, int, int, float]  # (s, d, t, value)


def open_output_auto(path: str, mode: str = "wt"):
    """自动打开普通文本或 gzip 输出"""
    if path.endswith(".gz"):
        return gzip.open(path, mode, encoding="utf-8", newline="")
    return open(path, mode, encoding="utf-8", newline="")


def parse_line(line: str, line_no: int) -> Tuple[int, int, int, float]:
    """
    输入一行 5D 稀疏张量:
        t s d p b value
    返回聚合后的 3D 键:
        s d t value
    """
    stripped = line.strip()

    # 跳过空行 / 注释行
    if not stripped or stripped.startswith("#") or stripped.startswith("%"):
        raise ValueError("SKIP")

    parts = stripped.split()

    # 非标准数据行，直接跳过
    if len(parts) < 6:
        raise ValueError("SKIP")

    try:
        # 原始 5D 顺序: t, s, d, p, b, value
        t = int(parts[0])
        s = int(parts[1])
        d = int(parts[2])
        value = float(parts[5])
    except Exception:
        raise ValueError("SKIP")

    return s, d, t, value


def read_records(input_path: str) -> Iterator[Record3D]:
    """
    以二进制逐行读取，先尝试 utf-8，失败则退回 latin1
    """
    opener = gzip.open if input_path.endswith(".gz") else open

    with opener(input_path, "rb") as f:
        for line_no, raw in enumerate(f, start=1):
            # 去掉 UTF-8 BOM
            if line_no == 1 and raw.startswith(codecs.BOM_UTF8):
                raw = raw[len(codecs.BOM_UTF8):]

            # 先尝试 utf-8，失败则退回 latin1
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError:
                line = raw.decode("latin1")

            try:
                yield parse_line(line, line_no)
            except ValueError as e:
                if str(e) == "SKIP":
                    continue
                raise


def batched(iterable: Iterable[Record3D], batch_size: int) -> Iterator[List[Record3D]]:
    batch: List[Record3D] = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def init_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute("PRAGMA journal_mode = WAL;")
    cur.execute("PRAGMA synchronous = OFF;")
    cur.execute("PRAGMA temp_store = MEMORY;")
    cur.execute("PRAGMA cache_size = -200000;")

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS agg (
            s   INTEGER NOT NULL,
            d   INTEGER NOT NULL,
            t   INTEGER NOT NULL,
            val REAL    NOT NULL,
            PRIMARY KEY (s, d, t)
        )
        """
    )
    conn.commit()
    return conn


def aggregate_to_db(input_path: str, db_path: str, batch_size: int = 50000) -> dict:
    conn = init_db(db_path)
    cur = conn.cursor()

    sql = (
        "INSERT INTO agg (s, d, t, val) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(s, d, t) DO UPDATE SET val = val + excluded.val"
    )

    line_count = 0
    inserted_count = 0
    s_max = d_max = t_max = None

    def source() -> Iterator[Record3D]:
        nonlocal line_count, s_max, d_max, t_max
        for s, d, t, v in read_records(input_path):
            line_count += 1
            if s_max is None or s > s_max:
                s_max = s
            if d_max is None or d > d_max:
                d_max = d
            if t_max is None or t > t_max:
                t_max = t
            yield (s, d, t, v)

    for batch in batched(source(), batch_size):
        cur.executemany(sql, batch)
        conn.commit()
        inserted_count += len(batch)

        if inserted_count % (batch_size * 10) == 0:
            print(f"[INFO] 已处理 {inserted_count:,} 行", file=sys.stderr)

    cur.execute("SELECT COUNT(*) FROM agg")
    nnz_3d = cur.fetchone()[0]

    cur.execute("SELECT COUNT(DISTINCT s), COUNT(DISTINCT d), COUNT(DISTINCT t) FROM agg")
    uniq_s, uniq_d, uniq_t = cur.fetchone()

    conn.close()

    return {
        "input_rows": line_count,
        "output_nnz": nnz_3d,
        "max_s": s_max,
        "max_d": d_max,
        "max_t": t_max,
        "unique_s": uniq_s,
        "unique_d": uniq_d,
        "unique_t": uniq_t,
    }


def iter_output_rows(db_path: str, output_order: str):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    if output_order == "sdt":
        sql = "SELECT s, d, t, val FROM agg ORDER BY s, d, t"
    elif output_order == "tsd":
        sql = "SELECT t, s, d, val FROM agg ORDER BY t, s, d"
    else:
        raise ValueError(f"不支持的输出顺序: {output_order}")

    for row in cur.execute(sql):
        yield row

    conn.close()


def format_value(x: float) -> str:
    if float(x).is_integer():
        return str(int(x))
    return f"{x:.12g}"


def write_output(db_path: str, output_path: str, output_order: str) -> None:
    with open_output_auto(output_path, "wt") as f:
        for row in iter_output_rows(db_path, output_order):
            a, b, c, v = row
            f.write(f"{a} {b} {c} {format_value(v)}\n")


def write_meta(output_path: str, meta: dict, output_order: str) -> str:
    meta_path = output_path + ".meta.txt"
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write("3D tensor extraction summary\n")
        f.write("===========================\n")
        f.write("Aggregation rule: Y(s,d,t) = sum_{p,b} X(t,s,d,p,b)\n")
        f.write(f"Output order: {output_order}\n")
        f.write(f"Input rows: {meta['input_rows']}\n")
        f.write(f"Output nnz: {meta['output_nnz']}\n")
        f.write(f"Unique source nodes: {meta['unique_s']}\n")
        f.write(f"Unique destination nodes: {meta['unique_d']}\n")
        f.write(f"Unique time bins: {meta['unique_t']}\n")
        f.write(f"Max source index: {meta['max_s']}\n")
        f.write(f"Max destination index: {meta['max_d']}\n")
        f.write(f"Max time index: {meta['max_t']}\n")
        f.write("Index base is preserved from the input file.\n")
    return meta_path


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="从 5D 稀疏张量中提取 3D OD-time 稀疏张量"
    )
    p.add_argument("--input", required=True, help="输入 5D 文件，支持 .tns / .tns.gz")
    p.add_argument("--output", required=True, help="输出 3D 文件，支持 .tns / .tns.gz")
    p.add_argument(
        "--output-order",
        choices=["sdt", "tsd"],
        default="sdt",
        help="输出顺序：sdt -> 's d t value'，tsd -> 't s d value'"
    )
    p.add_argument(
        "--db-path",
        default=None,
        help="中间 SQLite 数据库路径；不填则自动放到临时文件"
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=50000,
        help="批量写入 SQLite 的 batch 大小"
    )
    p.add_argument(
        "--keep-db",
        action="store_true",
        help="保留中间 SQLite 文件"
    )
    return p


def main() -> int:
    args = build_argparser().parse_args()

    input_path = args.input
    output_path = args.output

    if not os.path.exists(input_path):
        print(f"[ERROR] 输入文件不存在: {input_path}", file=sys.stderr)
        return 1

    if args.db_path is None:
        tmp = tempfile.NamedTemporaryFile(prefix="od3d_agg_", suffix=".sqlite", delete=False)
        db_path = tmp.name
        tmp.close()
        remove_db = not args.keep_db
    else:
        db_path = args.db_path
        remove_db = False

    try:
        print(f"[INFO] 开始聚合: {input_path}", file=sys.stderr)
        print(f"[INFO] 中间数据库: {db_path}", file=sys.stderr)

        meta = aggregate_to_db(input_path, db_path, batch_size=args.batch_size)

        print(f"[INFO] 开始写出 3D 数据集: {output_path}", file=sys.stderr)
        write_output(db_path, output_path, args.output_order)
        meta_path = write_meta(output_path, meta, args.output_order)

        print("[DONE] 提取完成", file=sys.stderr)
        print(f"[DONE] 3D 文件: {output_path}", file=sys.stderr)
        print(f"[DONE] 统计文件: {meta_path}", file=sys.stderr)
        return 0

    finally:
        if remove_db and os.path.exists(db_path):
            try:
                os.remove(db_path)
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())