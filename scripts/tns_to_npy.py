#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
把 .tns / .tns.gz 稀疏张量文件转换为:
1) dense .npy
2) sparse coo .npz

输入格式（通用）:
    i1 i2 ... ik value

例如三维:
    s d t value

例如五维:
    t s d p b value

说明:
- 前 k 列是坐标
- 最后一列是数值
- 自动跳过空行、# 注释、% 注释
- 若同一个坐标重复出现，会自动累加
"""

from __future__ import annotations

import argparse
import codecs
import gzip
import os
import sys
from typing import List, Tuple

import numpy as np


def open_binary_auto(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rb")
    return open(path, "rb")


def parse_shape(shape_str: str | None):
    if not shape_str:
        return None
    return tuple(int(x.strip()) for x in shape_str.split(",") if x.strip())


def parse_dtype(dtype_str: str):
    mapping = {
        "float32": np.float32,
        "float64": np.float64,
        "int32": np.int32,
        "int64": np.int64,
    }
    if dtype_str not in mapping:
        raise ValueError(f"不支持的 dtype: {dtype_str}")
    return mapping[dtype_str]


def read_tns(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    读取 .tns/.tns.gz
    返回:
        coords: (nnz, ndim) int64
        vals:   (nnz,) float64
    """
    coords: List[List[int]] = []
    vals: List[float] = []
    ndim = None

    with open_binary_auto(path) as f:
        for line_no, raw in enumerate(f, start=1):
            if line_no == 1 and raw.startswith(codecs.BOM_UTF8):
                raw = raw[len(codecs.BOM_UTF8):]

            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError:
                line = raw.decode("latin1")

            line = line.strip()
            if not line or line.startswith("#") or line.startswith("%"):
                continue

            parts = line.split()
            if len(parts) < 2:
                continue

            this_ndim = len(parts) - 1
            if ndim is None:
                ndim = this_ndim
            elif this_ndim != ndim:
                print(f"[WARN] 第 {line_no} 行列数异常，已跳过: {line}", file=sys.stderr)
                continue

            try:
                idx = [int(x) for x in parts[:-1]]
                val = float(parts[-1])
            except Exception:
                print(f"[WARN] 第 {line_no} 行解析失败，已跳过: {line}", file=sys.stderr)
                continue

            coords.append(idx)
            vals.append(val)

    if not coords:
        raise ValueError("没有读取到有效数据行")

    return np.asarray(coords, dtype=np.int64), np.asarray(vals, dtype=np.float64)


def infer_index_base(coords: np.ndarray, mode: str) -> int:
    """
    auto:
      - 若最小坐标 >= 1，则认为是 1-based
      - 否则认为是 0-based
    """
    if mode == "0":
        return 0
    if mode == "1":
        return 1

    min_idx = int(coords.min())
    return 1 if min_idx >= 1 else 0


def shift_coords(coords: np.ndarray, index_base: int) -> np.ndarray:
    shifted = coords.copy()
    shifted -= index_base
    if shifted.min() < 0:
        raise ValueError(
            f"索引基设置有误：减去 index_base={index_base} 后出现负索引"
        )
    return shifted


def infer_shape(coords0: np.ndarray, user_shape):
    if user_shape is not None:
        if len(user_shape) != coords0.shape[1]:
            raise ValueError(
                f"--shape 维度数不匹配：文件是 {coords0.shape[1]} 维，但你给的是 {len(user_shape)} 维"
            )
        max_needed = tuple(coords0.max(axis=0) + 1)
        for i, (u, m) in enumerate(zip(user_shape, max_needed)):
            if u < m:
                raise ValueError(
                    f"--shape 第 {i} 维太小：你给的是 {u}，但至少需要 {m}"
                )
        return tuple(user_shape)

    return tuple((coords0.max(axis=0) + 1).tolist())


def save_dense_npy(coords0: np.ndarray, vals: np.ndarray, shape, dtype, output_path: str):
    arr = np.zeros(shape, dtype=dtype)
    np.add.at(arr, tuple(coords0.T), vals.astype(dtype, copy=False))
    np.save(output_path, arr)
    return arr.shape, arr.dtype


def save_coo_npz(coords0: np.ndarray, vals: np.ndarray, shape, dtype, output_path: str):
    vals = vals.astype(dtype, copy=False)
    np.savez_compressed(output_path, coords=coords0, values=vals, shape=np.asarray(shape, dtype=np.int64))
    return shape, vals.dtype


def write_meta(meta_path: str, *,
               input_path: str,
               output_path: str,
               mode: str,
               nnz: int,
               ndim: int,
               shape,
               index_base: int,
               dtype):
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write("TNS conversion summary\n")
        f.write("======================\n")
        f.write(f"Input file: {input_path}\n")
        f.write(f"Output file: {output_path}\n")
        f.write(f"Mode: {mode}\n")
        f.write(f"NNZ rows read: {nnz}\n")
        f.write(f"Tensor order: {ndim}\n")
        f.write(f"Shape: {shape}\n")
        f.write(f"Index base used: {index_base}\n")
        f.write(f"Output dtype: {dtype}\n")


def build_argparser():
    p = argparse.ArgumentParser(description="把 .tns/.tns.gz 转成 .npy 或稀疏 .npz")
    p.add_argument("--input", required=True, help="输入文件: .tns 或 .tns.gz")
    p.add_argument("--output", required=True, help="输出文件: dense 用 .npy，coo 用 .npz")
    p.add_argument(
        "--mode",
        choices=["dense", "coo"],
        default="dense",
        help="dense: 输出稠密 .npy；coo: 输出稀疏 .npz"
    )
    p.add_argument(
        "--shape",
        default=None,
        help="张量形状，例如 11154,8711,3761；不填则自动按最大索引推断"
    )
    p.add_argument(
        "--index-base",
        choices=["auto", "0", "1"],
        default="auto",
        help="输入 .tns 的索引起始方式；auto 会自动判断"
    )
    p.add_argument(
        "--dtype",
        choices=["float32", "float64", "int32", "int64"],
        default="float32",
        help="输出 dtype"
    )
    return p


def main():
    args = build_argparser().parse_args()

    if not os.path.exists(args.input):
        print(f"[ERROR] 输入文件不存在: {args.input}", file=sys.stderr)
        return 1

    print(f"[INFO] 读取文件: {args.input}", file=sys.stderr)
    coords, vals = read_tns(args.input)

    ndim = coords.shape[1]
    nnz = coords.shape[0]

    index_base = infer_index_base(coords, args.index_base)
    print(f"[INFO] 检测到张量阶数: {ndim}", file=sys.stderr)
    print(f"[INFO] 读取到非零条目数: {nnz}", file=sys.stderr)
    print(f"[INFO] 使用 index base: {index_base}", file=sys.stderr)

    coords0 = shift_coords(coords, index_base)
    shape = infer_shape(coords0, parse_shape(args.shape))
    dtype = parse_dtype(args.dtype)

    print(f"[INFO] 目标 shape: {shape}", file=sys.stderr)
    print(f"[INFO] 输出模式: {args.mode}", file=sys.stderr)

    if args.mode == "dense":
        total_elems = int(np.prod(shape))
        est_bytes = total_elems * np.dtype(dtype).itemsize
        est_gb = est_bytes / (1024 ** 3)
        print(f"[INFO] 预计 dense 数组大小: {est_gb:.3f} GB", file=sys.stderr)

        if est_gb > 8:
            print("[WARN] dense .npy 可能非常大，建议改用 --mode coo", file=sys.stderr)

        out_shape, out_dtype = save_dense_npy(coords0, vals, shape, dtype, args.output)
    else:
        out_shape, out_dtype = save_coo_npz(coords0, vals, shape, dtype, args.output)

    meta_path = args.output + ".meta.txt"
    write_meta(
        meta_path,
        input_path=args.input,
        output_path=args.output,
        mode=args.mode,
        nnz=nnz,
        ndim=ndim,
        shape=out_shape,
        index_base=index_base,
        dtype=out_dtype
    )

    print(f"[DONE] 输出完成: {args.output}", file=sys.stderr)
    print(f"[DONE] 统计文件: {meta_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())