#!/usr/bin/env python3
"""
MAT文件转NPY文件工具
功能：将.mat文件中的变量转换为.npy格式，支持批量转换和多种选项

本版本默认：
- 强制 float32（把 float64 统一转 float32）
- 强制 C-order（保证 npy header 里 fortran_order=False）
- 输出生成新文件名：在末尾加 _f32.npy（不覆盖原文件）
"""

import sys
import os
import argparse
import scipy.io as sio
import numpy as np
from pathlib import Path


def _maybe_convert_array(var_data, force_float32=True, force_c_order=True):
    """
    只对“数值 ndarray”做转换：
    - float -> float32（可选）
    - 强制 C contiguous（可选）
    返回：(out, dtype_changed, order_changed, skipped_reason)
    """
    if not isinstance(var_data, np.ndarray):
        return var_data, False, False, "not_ndarray"

    # object 数组通常是 struct/cell，别乱动
    if var_data.dtype == np.object_:
        return var_data, False, False, "dtype_object"

    if not np.issubdtype(var_data.dtype, np.number):
        return var_data, False, False, f"non_numeric({var_data.dtype})"

    out = var_data
    dtype_changed = False
    order_changed = False

    # 1) 强制 float32（只对浮点）
    if force_float32 and np.issubdtype(out.dtype, np.floating):
        if out.dtype != np.float32:
            out = out.astype(np.float32, copy=False)
            dtype_changed = True

    # 2) 强制 C contiguous
    if force_c_order:
        if not out.flags["C_CONTIGUOUS"]:
            out = np.ascontiguousarray(out)
            order_changed = True

    return out, dtype_changed, order_changed, ""


def _output_path(output_dir, mat_name, safe_var_name, separate_folders, force_float32):
    """
    默认生成新文件名：
    - force_float32=True  -> *_f32.npy
    - force_float32=False -> *.npy
    """
    suffix = "_f32.npy" if force_float32 else ".npy"

    if separate_folders:
        var_dir = os.path.join(output_dir, f"{mat_name}_{safe_var_name}")
        os.makedirs(var_dir, exist_ok=True)
        return os.path.join(var_dir, f"{safe_var_name}{suffix}")
    else:
        return os.path.join(output_dir, f"{mat_name}_{safe_var_name}{suffix}")


def convert_mat_to_npy(mat_file_path, output_dir=None, variables=None,
                      overwrite=False, verbose=False, separate_folders=False,
                      force_float32=True, force_c_order=True):
    try:
        if not os.path.exists(mat_file_path):
            print(f"错误: 文件 '{mat_file_path}' 不存在")
            return False

        if output_dir is None:
            output_dir = os.path.dirname(mat_file_path) or '.'
        os.makedirs(output_dir, exist_ok=True)

        mat_name = Path(mat_file_path).stem

        if verbose:
            print(f"正在转换: {mat_file_path}")
            print(f"输出目录: {output_dir}")
            print(f"force_float32={force_float32}, force_c_order={force_c_order}")
            print("命名规则: 默认生成新文件名（float32时输出 *_f32.npy）")
            print("-" * 60)

        mat_data = sio.loadmat(mat_file_path)

        user_vars = {k: v for k, v in mat_data.items() if not k.startswith('__')}
        if not user_vars:
            print("警告: 文件中没有找到用户定义的变量")
            return True

        if variables:
            user_vars = {k: v for k, v in user_vars.items() if k in variables}
            if not user_vars:
                print(f"错误: 未找到指定的变量: {variables}")
                return False

        converted_count = 0
        for var_name, var_data in user_vars.items():
            safe_var_name = "".join(c for c in var_name if c.isalnum() or c in ('_', '-')).rstrip()
            if not safe_var_name:
                safe_var_name = f"variable_{converted_count}"

            output_path = _output_path(output_dir, mat_name, safe_var_name, separate_folders, force_float32)

            if os.path.exists(output_path) and not overwrite:
                if verbose:
                    print(f"跳过 {var_name} -> {os.path.basename(output_path)} (目标文件已存在，未开启覆盖)")
                continue

            try:
                out, dtype_changed, order_changed, reason = _maybe_convert_array(
                    var_data,
                    force_float32=force_float32,
                    force_c_order=force_c_order
                )

                np.save(output_path, out)
                converted_count += 1

                if verbose:
                    print(f"转换 {var_name} -> {output_path}")
                    if isinstance(out, np.ndarray):
                        size_mb = out.nbytes / (1024 * 1024)
                        print(f"  out.shape={out.shape} out.dtype={out.dtype} size={size_mb:.2f}MB")
                        print(f"  C_CONTIGUOUS={out.flags['C_CONTIGUOUS']} F_CONTIGUOUS={out.flags['F_CONTIGUOUS']}")
                        if dtype_changed:
                            print("  [convert] dtype -> float32")
                        if order_changed:
                            print("  [convert] order -> C contiguous")
                        if reason:
                            print(f"  [note] {reason}")
                    else:
                        print(f"  [note] saved non-ndarray type={type(out)} reason={reason}")

            except Exception as e:
                print(f"错误: 无法转换变量 '{var_name}': {str(e)}")

        print(f"\n转换完成! 成功保存 {converted_count}/{len(user_vars)} 个变量")
        return True

    except Exception as e:
        print(f"转换过程中出错: {str(e)}")
        return False


def convert_directory(input_dir, output_dir=None, **kwargs):
    input_dir = Path(input_dir)

    if not input_dir.exists():
        print(f"错误: 目录 '{input_dir}' 不存在")
        return False

    mat_files = list(input_dir.glob("**/*.mat"))
    if not mat_files:
        print(f"在 '{input_dir}' 中未找到.mat文件")
        return False

    print(f"找到 {len(mat_files)} 个MAT文件")

    success_count = 0
    for mat_file in mat_files:
        print(f"\n处理文件: {mat_file}")

        if output_dir:
            relative_path = mat_file.relative_to(input_dir)
            file_output_dir = Path(output_dir) / relative_path.parent / mat_file.stem
        else:
            file_output_dir = None

        if convert_mat_to_npy(str(mat_file), file_output_dir, **kwargs):
            success_count += 1

    print(f"\n批量转换完成! 成功转换 {success_count}/{len(mat_files)} 个文件")
    return success_count > 0


def main():
    parser = argparse.ArgumentParser(
        description="MAT文件转NPY格式工具（默认：生成 *_f32.npy，不覆盖原文件）",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('input_path', help='输入的MAT文件路径或包含MAT文件的目录')
    parser.add_argument('output_dir', nargs='?', help='输出目录（可选）')

    parser.add_argument('-v', '--variables', nargs='+', help='指定要转换的变量名（空格分隔）')
    parser.add_argument('-b', '--batch', action='store_true', help='批量转换目录中的所有MAT文件')
    parser.add_argument('-o', '--overwrite', action='store_true', help='覆盖目标输出文件（不会动原始文件）')
    parser.add_argument('--verbose', action='store_true', help='显示详细信息')
    parser.add_argument('--separate-folders', action='store_true', help='为每个变量创建单独文件夹')

    parser.add_argument('--no-force-float32', dest='force_float32', action='store_false',
                        help='关闭强制 float32（关闭后输出文件名不带 _f32）')
    parser.add_argument('--no-force-c-order', dest='force_c_order', action='store_false',
                        help='关闭强制 C-order')
    parser.set_defaults(force_float32=True, force_c_order=True)

    args = parser.parse_args()

    input_path = Path(args.input_path)
    if not input_path.exists():
        print(f"错误: 路径 '{args.input_path}' 不存在")
        return 1

    if args.batch and input_path.is_dir():
        success = convert_directory(
            input_path,
            args.output_dir,
            variables=args.variables,
            overwrite=args.overwrite,
            verbose=args.verbose,
            separate_folders=args.separate_folders,
            force_float32=args.force_float32,
            force_c_order=args.force_c_order
        )
    elif input_path.is_file() and input_path.suffix.lower() == '.mat':
        success = convert_mat_to_npy(
            str(input_path),
            args.output_dir,
            variables=args.variables,
            overwrite=args.overwrite,
            verbose=args.verbose,
            separate_folders=args.separate_folders,
            force_float32=args.force_float32,
            force_c_order=args.force_c_order
        )
    else:
        print("错误: 输入必须是.mat文件或使用-b参数指定目录进行批量转换")
        return 1

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
