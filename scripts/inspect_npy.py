#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
查看 .npy / .npz 文件的详细信息

支持:
- .npy: 单个数组
- .npz: 多个数组（带 key）

输出内容:
- 文件类型
- shape / ndim / dtype
- size / nbytes
- strides
- C/F contiguous
- NaN / Inf 统计
- 数值统计(min/max/mean/std)（仅数值类型）
- 前几个元素预览
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

import numpy as np


def human_bytes(n: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    x = float(n)
    for u in units:
        if x < 1024.0:
            return f"{x:.2f} {u}"
        x /= 1024.0
    return f"{x:.2f} EB"


def preview_array(arr: np.ndarray, max_items: int = 20) -> str:
    flat = arr.ravel()
    n = min(len(flat), max_items)
    preview = flat[:n]
    return np.array2string(preview, threshold=max_items, edgeitems=max_items)


def safe_numeric_stats(arr: np.ndarray) -> dict[str, Any]:
    info: dict[str, Any] = {}

    if not np.issubdtype(arr.dtype, np.number):
        info["is_numeric"] = False
        return info

    info["is_numeric"] = True

    if np.issubdtype(arr.dtype, np.complexfloating):
        finite_mask = np.isfinite(arr.real) & np.isfinite(arr.imag)
        info["nan_count"] = int(np.isnan(arr.real).sum() + np.isnan(arr.imag).sum())
        info["inf_count"] = int(np.isinf(arr.real).sum() + np.isinf(arr.imag).sum())

        if finite_mask.any():
            abs_arr = np.abs(arr[finite_mask])
            info["min"] = float(abs_arr.min())
            info["max"] = float(abs_arr.max())
            info["mean"] = float(abs_arr.mean())
            info["std"] = float(abs_arr.std())
            info["note"] = "complex 数组统计基于绝对值 |x|"
        else:
            info["min"] = info["max"] = info["mean"] = info["std"] = None
        return info

    # 普通实数数组
    nan_mask = np.isnan(arr) if np.issubdtype(arr.dtype, np.floating) else np.zeros(arr.shape, dtype=bool)
    inf_mask = np.isinf(arr) if np.issubdtype(arr.dtype, np.floating) else np.zeros(arr.shape, dtype=bool)
    finite_mask = np.isfinite(arr) if np.issubdtype(arr.dtype, np.floating) else np.ones(arr.shape, dtype=bool)

    info["nan_count"] = int(nan_mask.sum())
    info["inf_count"] = int(inf_mask.sum())

    finite_vals = arr[finite_mask]
    if finite_vals.size > 0:
        info["min"] = float(finite_vals.min())
        info["max"] = float(finite_vals.max())
        info["mean"] = float(finite_vals.mean())
        info["std"] = float(finite_vals.std())
    else:
        info["min"] = info["max"] = info["mean"] = info["std"] = None

    return info


def print_array_info(name: str, arr: np.ndarray, preview_items: int) -> None:
    print("=" * 80)
    print(f"[数组名] {name}")
    print("-" * 80)
    print(f"shape                : {arr.shape}")
    print(f"ndim                 : {arr.ndim}")
    print(f"dtype                : {arr.dtype}")
    print(f"size(元素总数)        : {arr.size}")
    print(f"itemsize(字节)        : {arr.itemsize}")
    print(f"总内存占用           : {arr.nbytes} ({human_bytes(arr.nbytes)})")
    print(f"strides              : {arr.strides}")
    print(f"C_CONTIGUOUS         : {arr.flags['C_CONTIGUOUS']}")
    print(f"F_CONTIGUOUS         : {arr.flags['F_CONTIGUOUS']}")
    print(f"WRITEABLE            : {arr.flags['WRITEABLE']}")

    stats = safe_numeric_stats(arr)
    if stats.get("is_numeric", False):
        print(f"NaN 数量             : {stats.get('nan_count')}")
        print(f"Inf 数量             : {stats.get('inf_count')}")
        print(f"min                  : {stats.get('min')}")
        print(f"max                  : {stats.get('max')}")
        print(f"mean                 : {stats.get('mean')}")
        print(f"std                  : {stats.get('std')}")
        if "note" in stats:
            print(f"note                 : {stats['note']}")
    else:
        print("数值统计             : 非数值类型，跳过")

    print(f"前 {preview_items} 个元素预览  :")
    print(preview_array(arr, max_items=preview_items))
    print()


def inspect_npy(path: str, preview_items: int, mmap: bool) -> int:
    mmap_mode = "r" if mmap else None
    arr = np.load(path, allow_pickle=False, mmap_mode=mmap_mode)

    print(f"文件路径             : {path}")
    print(f"文件类型             : .npy")
    print_array_info("array", arr, preview_items)
    return 0


def inspect_npz(path: str, preview_items: int, mmap: bool) -> int:
    # np.load 对 .npz 返回 NpzFile，不能像 .npy 那样真正 memmap 到各数组
    data = np.load(path, allow_pickle=False)
    keys = list(data.keys())

    print(f"文件路径             : {path}")
    print(f"文件类型             : .npz")
    print(f"包含数组个数         : {len(keys)}")
    print(f"keys / 变量名         : {keys}")
    print()

    for k in keys:
        arr = data[k]
        print_array_info(k, arr, preview_items)

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="查看 .npy / .npz 文件的详细信息")
    parser.add_argument("--input", required=True, help="输入文件路径（.npy 或 .npz）")
    parser.add_argument("--preview-items", type=int, default=20, help="预览前多少个元素")
    parser.add_argument(
        "--no-mmap",
        action="store_true",
        help="读取 .npy 时不使用 mmap（默认会用 mmap，更适合大文件）"
    )
    args = parser.parse_args()

    path = args.input
    if not os.path.exists(path):
        print(f"[ERROR] 文件不存在: {path}", file=sys.stderr)
        return 1

    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".npy":
            return inspect_npy(path, args.preview_items, mmap=not args.no_mmap)
        elif ext == ".npz":
            return inspect_npz(path, args.preview_items, mmap=not args.no_mmap)
        else:
            print(f"[ERROR] 仅支持 .npy 或 .npz，当前文件: {ext}", file=sys.stderr)
            return 1
    except Exception as e:
        print(f"[ERROR] 读取失败: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())