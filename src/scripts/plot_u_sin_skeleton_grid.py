#!/usr/bin/env python3
"""archive/u_sin_skeleton.png に dx = int(1.2**23) 間隔の縦横グリッドを重ねた図を archive に保存する。

リポジトリルートから実行: python src/scripts/plot_u_sin_skeleton_grid.py
入力既定: Result/SutureFractal_PaperFigure/archive/u_sin_skeleton.png
出力既定: Result/SutureFractal_PaperFigure/archive/u_sin_skeleton_grid_dx_int_1p2_pow23.png
論文用 PDF は export_png_to_pdf.py でルートへ出力。
"""

import matplotlib

matplotlib.use("Agg")

from pathlib import Path

from sin_wave_fractal import plot_image_grid_base_power

REPO_ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = REPO_ROOT / "Result" / "SutureFractal_PaperFigure"
ARCHIVE_DIR = FIGURE_DIR / "archive"
DEFAULT_IMG = ARCHIVE_DIR / "u_sin_skeleton.png"
DEFAULT_OUT = ARCHIVE_DIR / "u_sin_skeleton_grid_dx_int_1p2_pow23.png"


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    plot_image_grid_base_power(
        DEFAULT_IMG,
        base=1.2,
        power=23,
        save_path=DEFAULT_OUT,
        show=False,
    )


if __name__ == "__main__":
    main()
