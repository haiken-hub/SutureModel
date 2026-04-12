#!/usr/bin/env python3
"""
論文用 PDF をページごとにラスタライズし、RGB の PNG として保存する。

依存: pymupdf（PyMuPDF）

リポジトリルートから:
  pip install pymupdf
  python src/scripts/export_paper_pdfs_to_rgb_png.py

既定では次の PDF を ``Result/SutureFractal_PaperFigure/archive/`` に
``<元ファイル名>_rgb.png`` で出力する。
"""

from __future__ import annotations

import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = REPO_ROOT / "Result" / "SutureFractal_PaperFigure"
ARCHIVE_DIR = FIGURE_DIR / "archive"

DEFAULT_PDFS = [
    FIGURE_DIR / "Gaussian_Kernel_LowImage_0.pdf",
    FIGURE_DIR / "Gaussian_Kernel_Skeleton_0.pdf",
    FIGURE_DIR / "u_sin_skeleton_grid_dx_int_1p2_pow23.pdf",
    FIGURE_DIR / "PerModelFigure.pdf",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="論文用 PDF を RGB PNG にラスタライズ")
    parser.add_argument(
        "--dpi",
        type=float,
        default=200.0,
        help="ラスタライズ解像度（既定 200）",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=f"出力先（既定: {ARCHIVE_DIR}）",
    )
    parser.add_argument(
        "pdfs",
        nargs="*",
        type=Path,
        help="変換する PDF（省略時は既定の 4 ファイル）",
    )
    args = parser.parse_args()

    try:
        import fitz  # PyMuPDF
    except ImportError as e:
        raise SystemExit(
            "PyMuPDF が必要です。次を実行してください: pip install pymupdf"
        ) from e

    out_dir = args.out_dir or ARCHIVE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    zoom = args.dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    pdf_list = [Path(p) for p in args.pdfs] if args.pdfs else DEFAULT_PDFS

    for pdf_path in pdf_list:
        if not pdf_path.is_file():
            print(f"スキップ（なし）: {pdf_path}")
            continue
        doc = fitz.open(pdf_path)
        stem = pdf_path.stem
        if len(doc) == 1:
            pix = doc[0].get_pixmap(matrix=mat, alpha=False)
            out_path = out_dir / f"{stem}_rgb.png"
            pix.save(out_path)
            print(f"保存: {out_path} ({pix.width}x{pix.height} RGB)")
        else:
            for i in range(len(doc)):
                pix = doc[i].get_pixmap(matrix=mat, alpha=False)
                out_path = out_dir / f"{stem}_p{i + 1}_rgb.png"
                pix.save(out_path)
                print(f"保存: {out_path} ({pix.width}x{pix.height} RGB)")
        doc.close()


if __name__ == "__main__":
    main()
