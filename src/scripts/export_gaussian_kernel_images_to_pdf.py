#!/usr/bin/env python3
"""
Gaussian Kernel の代表 PNG（Low / Skeleton）を PDF にし、論文用フォルダへ保存する。

実際に色の差がある RGB のみそのまま埋め込み。
グレー／実質グレー（R≈G≈B）は ScalingFractalTools.figure_style.FIGURE_SCALAR_CMAP で疑似カラー化。

リポジトリルートから: python src/scripts/export_gaussian_kernel_images_to_pdf.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from paper_figure_pdf_color import save_png_as_pdf_with_fallbacks

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULT = REPO_ROOT / "Result"
OUT = RESULT / "SutureFractal_PaperFigure"

PAIRS = [
    (
        RESULT / "KernelDesign" / "Gaussian_Kernel" / "LowImage" / "Gaussian_image_0.png",
        OUT / "Gaussian_Kernel_LowImage_0.pdf",
    ),
    (
        RESULT / "KernelDesign" / "Gaussian_Kernel" / "SkeletonizeImage" / "Gaussian_skeleton_0.png",
        OUT / "Gaussian_Kernel_Skeleton_0.pdf",
    ),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for png_path, pdf_path in PAIRS:
        if not png_path.is_file():
            print(f"スキップ（ファイルなし）: {png_path}", file=sys.stderr)
            continue
        save_png_as_pdf_with_fallbacks(png_path, pdf_path, resolution=150.0)
        print(f"保存: {pdf_path}")


if __name__ == "__main__":
    main()
