#!/usr/bin/env python3
"""
Gaussian_skeleton_0.png に対し、旧 box_scaler_preview と同型の
「各ボックスサイズでの histogramdd 格子 H の 5 列マルチパネル」を保存する。

計算は ScalingFractalTools.module1（_load_thresholded + box_count_histogram_2d）に準拠。

リポジトリルートから:
  python src/scripts/gaussian_skeleton_box_scaler_preview_visualize.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ScalingFractalTools.module1 as sft_m1


def main() -> None:
    parser = argparse.ArgumentParser(description="Gaussian skeleton の box_scaler_preview 型マルチパネル")
    parser.add_argument("--base", type=float, default=1.2)
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="入力 PNG（既定: Result/.../Gaussian_skeleton_0.png）",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="出力 PNG（既定: SutureFractal_PaperFigure/archive/gaussian_skeleton_0_box_scaler_preview_multipanel.png）",
    )
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[2]
    img_path = args.image or (
        repo
        / "Result"
        / "KernelDesign"
        / "Gaussian_Kernel"
        / "SkeletonizeImage"
        / "Gaussian_skeleton_0.png"
    )
    out_dir = repo / "Result" / "SutureFractal_PaperFigure" / "archive"
    out_path = args.out or (out_dir / "gaussian_skeleton_0_box_scaler_preview_multipanel.png")

    if not img_path.is_file():
        raise FileNotFoundError(f"画像がありません: {img_path}")

    result = sft_m1.box_scaler_preview_histogram_multipanel(str(img_path), base=args.base)
    if isinstance(result, str):
        raise RuntimeError(f"処理に失敗: {result}")

    _counts, fig = result
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"保存: {out_path}（ボックスカウント {len(_counts)} スケール）")


if __name__ == "__main__":
    main()
