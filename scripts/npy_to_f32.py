#!/usr/bin/env python3
import argparse
import numpy as np
from pathlib import Path

def convert_one(in_path: Path, out_path: Path, verbose: bool):
    x = np.load(in_path)

    if verbose:
        print(f"[in ] {in_path}")
        print(f"  shape={x.shape} dtype={x.dtype}")
        print(f"  C={x.flags['C_CONTIGUOUS']} F={x.flags['F_CONTIGUOUS']}")

    # 强制 float32 + C contiguous
    y = np.asarray(x, dtype=np.float32, order='C')

    if verbose:
        print(f"[out] {out_path}")
        print(f"  shape={y.shape} dtype={y.dtype}")
        print(f"  C={y.flags['C_CONTIGUOUS']} F={y.flags['F_CONTIGUOUS']}")

    np.save(out_path, y)

def main():
    ap = argparse.ArgumentParser(description="Convert NPY to float32 + C-order")
    ap.add_argument("input", help="input .npy file or directory")
    ap.add_argument("--out", default=None, help="output file (if input is file) or output dir (if input is dir)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    inp = Path(args.input)
    if not inp.exists():
        raise SystemExit(f"not found: {inp}")

    if inp.is_file():
        if inp.suffix.lower() != ".npy":
            raise SystemExit("input file must be .npy")

        out = Path(args.out) if args.out else inp.with_name(inp.stem + "_f32.npy")
        if out.exists() and not args.overwrite:
            raise SystemExit(f"output exists (use --overwrite): {out}")

        convert_one(inp, out, args.verbose)
        print("done.")
        return

    # directory mode
    out_dir = Path(args.out) if args.out else inp
    out_dir.mkdir(parents=True, exist_ok=True)

    npy_files = sorted(inp.glob("**/*.npy"))
    if not npy_files:
        raise SystemExit(f"no .npy files in dir: {inp}")

    for f in npy_files:
        rel = f.relative_to(inp)
        out_f = out_dir / rel
        out_f = out_f.with_name(out_f.stem + "_f32.npy")
        out_f.parent.mkdir(parents=True, exist_ok=True)

        if out_f.exists() and not args.overwrite:
            if args.verbose:
                print(f"[skip] exists: {out_f}")
            continue

        convert_one(f, out_f, args.verbose)

    print("done.")

if __name__ == "__main__":
    main()
