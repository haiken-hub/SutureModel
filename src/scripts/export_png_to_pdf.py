#!/usr/bin/env python3
"""
archive 内の PNG を論文用 PDF に書き出す（SutureFractal_PaperFigure ルートへ）。

実質グレー画像は ``paper_figure_pdf_color`` 経由で FIGURE_SCALAR_CMAP により疑似カラー化する。
フォールバック順: Pillow+matplotlib → Matplotlib のみ → macOS sips

リポジトリルートから実行: python src/scripts/export_png_to_pdf.py
入力: Result/SutureFractal_PaperFigure/archive/ の PNG
出力: Result/SutureFractal_PaperFigure/*.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

from paper_figure_pdf_color import save_png_as_pdf_with_fallbacks

REPO_ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = REPO_ROOT / "Result" / "SutureFractal_PaperFigure"
ARCHIVE_DIR = FIGURE_DIR / "archive"

PAIRS = [
    (ARCHIVE_DIR / "sin_regression_ranges.png", FIGURE_DIR / "sin_regression_ranges.pdf"),
    (
        ARCHIVE_DIR / "u_sin_skeleton_grid_dx_int_1p2_pow23.png",
        FIGURE_DIR / "u_sin_skeleton_grid_dx_int_1p2_pow23.pdf",
    ),
    (
        ARCHIVE_DIR / "gaussian_skeleton_0_box_scaler_preview_multipanel.png",
        FIGURE_DIR / "gaussian_skeleton_0_box_scaler_preview_multipanel.pdf",
    ),
]


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    for png_path, pdf_path in PAIRS:
        if not png_path.is_file():
            print(f"スキップ（ファイルなし）: {png_path}", file=sys.stderr)
            continue
        save_png_as_pdf_with_fallbacks(png_path, pdf_path, resolution=150.0)
        print(f"保存: {pdf_path}")


if __name__ == "__main__":
    main()
