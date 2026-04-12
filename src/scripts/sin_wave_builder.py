#!/usr/bin/env python3
"""正弦波帯の2値画像を生成し、細線化して PNG を保存する（旧 SinWaveBuilder.ipynb）。

リポジトリルートから実行: python src/scripts/sin_wave_builder.py
出力既定: Result/SutureFractal_PaperFigure/archive/u_sin_skeleton.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage.morphology import skeletonize


def build_sin_band_mask(size: int = 512, amplitude: float = 100.0, period: float = 128.0) -> np.ndarray:
    half = size // 2
    x = np.arange(size, dtype=np.float64)[:, np.newaxis]
    y = np.arange(size, dtype=np.float64)[np.newaxis, :] - half
    s0 = amplitude * np.sin(2.0 * np.pi * x / period)
    s1 = amplitude * np.sin(2.0 * np.pi * (x + 1.0) / period)
    return ((y - s0) * (y - s1) <= 0.1).astype(np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sin wave band → skeleton PNG")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="出力 PNG（未指定時は SutureFractal_PaperFigure/archive/u_sin_skeleton.png）",
    )
    parser.add_argument("--no-show", action="store_true", help="プレビューを表示しない")
    args = parser.parse_args()

    if args.no_show:
        plt.switch_backend("Agg")

    repo_root = Path(__file__).resolve().parents[2]
    figure_dir = repo_root / "Result" / "SutureFractal_PaperFigure"
    archive_dir = figure_dir / "archive"
    figure_dir.mkdir(parents=True, exist_ok=True)
    archive_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output if args.output is not None else archive_dir / "u_sin_skeleton.png"

    u = build_sin_band_mask()
    u_skeleton = skeletonize(u != 0)

    if not args.no_show:
        plt.figure()
        plt.imshow(u)
        plt.title("2値マスク")
        plt.show()

        plt.figure()
        plt.title("細線化結果")
        plt.imshow(u_skeleton)
        plt.show()

    plt.imsave(out_path, u_skeleton.astype(float), cmap="gray")
    print(f"保存しました: {out_path}")


if __name__ == "__main__":
    main()
