#!/usr/bin/env python3
"""
ボックスカウントとスケール範囲別回帰（旧 2025_SinWave.ipynb）。
依存: NumPy, Matplotlib（ScalingFractalTools の box_scaler_preview と同等処理を内蔵）。

リポジトリルートから実行: python src/scripts/sin_wave_fractal.py
中間 PNG（回帰図など）既定: Result/SutureFractal_PaperFigure/archive/
論文用 PDF は export_png_to_pdf.py でルートへ出力。
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import matplotlib
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

from ScalingFractalTools.figure_style import (
    FIGURE_SCALAR_CMAP,
    GRID_HLINE_COLOR,
    GRID_VLINE_COLOR,
)

try:
    import japanize_matplotlib  # noqa: F401
except ImportError:
    pass

# sin 細線化画像の log-log 回帰で使うインデックス範囲（複数本の回帰直線を重ねる）
SIN_SKELETON_RANGES = [(0, 23), (23, 30), (0, 30)]


def _load_grayscale(path: str) -> np.ndarray:
    """画像を2次元グレースケール uint8 にそろえる（0–1 float PNG も可）。"""
    image = mpimg.imread(path)
    if image.ndim == 3:
        image = image[:, :, 0]
    if np.issubdtype(image.dtype, np.floating) and float(np.max(image)) <= 1.0 + 1e-6:
        return (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    return np.clip(image, 0, 255).astype(np.uint8)


def box_scaler_preview(
    file_path: str,
    base: float = 1.2,
    show_preview: bool = True,
) -> Union[list, str]:
    """
    ScalingFractalTools.module1.box_scaler_preview の PNG 分岐と同じ手順で
    各スケール dx のボックスカウント列を返す。
    """
    _, extension = os.path.splitext(file_path)
    extension = extension.lower()

    if extension not in (".jpg", ".jpeg", ".png", ".gif", ".tif", ".tiff"):
        return "error"

    gray = _load_grayscale(file_path)
    Lx, Ly = gray.shape

    thresholded_image = np.where(gray > 128, np.uint8(255), np.uint8(0))

    if show_preview:
        print("Imageの最大値: ", int(np.max(gray)))
        print("Imageの最小値: ", int(np.min(gray)))
        plt.figure()
        plt.imshow(thresholded_image)
        plt.colorbar()
        plt.show()

    t = ((thresholded_image > 0.3) * 255).astype(np.uint8)
    if int(t.max()) < 254:
        return "error"

    rows, cols = np.where(thresholded_image > 0)
    pixels = np.column_stack((rows, cols))
    if pixels.size == 0:
        return "error"

    dL = min(Lx, Ly)
    s = int(np.log(dL) / np.log(base))
    N = int(np.log(dL) / np.log(base))
    num_rows = (N + 4) // 5

    boxcount_list: list[int] = []

    if show_preview:
        fig, axs = plt.subplots(num_rows, 5, figsize=(13, 22))
        axs = np.atleast_2d(axs)
        for ax in axs.flat:
            ax.axis("off")

    for i in range(s):
        dx = int(base**i)
        H, _ = np.histogramdd(
            pixels,
            bins=(np.arange(0, Lx, dx), np.arange(0, Ly, dx)),
        )
        boxcount_list.append(int(np.sum(H > 0)))
        if show_preview and dx < dL:
            axs[i // 5, i % 5].imshow(H)
            axs[i // 5, i % 5].set_title(str(i))

    if show_preview:
        plt.tight_layout()
        plt.show()

    return boxcount_list


def user_defined_unique_multiple_ranges(
    List: Sequence,
    ranges: Sequence[tuple[int, int]],
    base: float = 1.2,
    label_prefix: str | None = None,
    ax=None,
    show_plot: bool = True,
    colors=None,
):
    """複数のインデックス範囲で log-log 回帰し、同一プロットに重ねる。"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    else:
        fig = ax.figure

    if colors is None:
        try:
            cmap = matplotlib.colormaps["tab10"]
        except (AttributeError, KeyError):
            cmap = plt.get_cmap("tab10")
        colors = [cmap(i) for i in range(len(ranges))]

    min_lower = min(r[0] for r in ranges)
    max_upper = max(r[1] for r in ranges)

    box_all = np.array(List[min_lower:max_upper])
    dx_raw_all = np.array([int(base ** (i + min_lower)) for i in range(len(box_all))])

    dx_u_all = np.unique(dx_raw_all)
    N_u_all = [np.mean(box_all[dx_raw_all == d]) for d in dx_u_all]
    dx_u_all = dx_u_all.astype(float)
    N_u_all = np.array(N_u_all, dtype=float)

    x_all = np.log(dx_u_all)
    y_all = np.log(N_u_all)
    ax.scatter(x_all, y_all, label="Data points", alpha=0.6, color="gray", s=50, zorder=1)

    results = []
    x_min_all = []
    x_max_all = []

    prefix = label_prefix if label_prefix is not None else "Range"

    for idx, (lowerlimit, upperlimit) in enumerate(ranges):
        box = np.array(List[lowerlimit:upperlimit])
        dx_raw = np.array([int(base ** (i + lowerlimit)) for i in range(len(box))])

        dx_u = np.unique(dx_raw)
        N_u = [np.mean(box[dx_raw == d]) for d in dx_u]
        dx_u = dx_u.astype(float)
        N_u = np.array(N_u, dtype=float)

        x = np.log(dx_u)
        y = np.log(N_u)
        a, b = np.polyfit(x, y, 1)

        label = f"{prefix} [{lowerlimit}:{upperlimit}]"
        ax.plot(
            x,
            a * x + b,
            label=f"{label} (fit, -a={-a:.4f})",
            linewidth=2.5,
            color=colors[idx],
            linestyle="-",
            zorder=2,
        )

        x_min_all.append(np.log(dx_u[0]))
        x_max_all.append(np.log(dx_u[-1]))

        results.append(-a)
        print(f"{label}: -a = {-a:.6f}")

    ax.set_xlim(min(x_min_all), max(x_max_all))
    ax.set_title("Effect of Scale Range", fontsize=14)
    ax.set_xlabel("dx (base = e)", fontsize=12)
    ax.set_ylabel("boxcount (base = e)", fontsize=12)
    ax.legend(fontsize=9, loc="best")
    ax.grid(True, alpha=0.3)

    if show_plot:
        plt.show()

    return fig, results


def user_defined_unique(
    lowerlimit: int,
    upperlimit: int,
    List: Sequence,
    base: float = 1.2,
    List2: Sequence | None = None,
    label1: str | None = None,
    label2: str | None = None,
    ax=None,
    show_plot: bool = True,
):
    """単一範囲の回帰。List2 指定時は2系列を比較。"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    else:
        fig = ax.figure

    box = np.array(List[lowerlimit:upperlimit])
    dx_raw = np.array([int(base ** (i + lowerlimit)) for i in range(len(box))])

    dx_u = np.unique(dx_raw)
    N_u = [np.mean(box[dx_raw == d]) for d in dx_u]
    dx_u = dx_u.astype(float)
    N_u = np.array(N_u, dtype=float)

    x = np.log(dx_u)
    y = np.log(N_u)
    a, b = np.polyfit(x, y, 1)

    l1 = label1 if label1 is not None else "Data 1"
    ax.scatter(x, y, label=f"{l1} (scatter)", alpha=0.7)
    ax.plot(x, a * x + b, label=f"{l1} (fit, -a={-a:.4f})", linewidth=2)

    x_min = np.log(dx_u[0])
    x_max = np.log(dx_u[-1])
    result1 = -a

    if List2 is not None:
        box2 = np.array(List2[lowerlimit:upperlimit])
        dx_raw2 = np.array([int(base ** (i + lowerlimit)) for i in range(len(box2))])

        dx_u2 = np.unique(dx_raw2)
        N_u2 = [np.mean(box2[dx_raw2 == d]) for d in dx_u2]
        dx_u2 = dx_u2.astype(float)
        N_u2 = np.array(N_u2, dtype=float)

        x2 = np.log(dx_u2)
        y2 = np.log(N_u2)
        a2, b2 = np.polyfit(x2, y2, 1)

        l2 = label2 if label2 is not None else "Data 2"
        ax.scatter(x2, y2, label=f"{l2} (scatter)", alpha=0.7)
        ax.plot(x2, a2 * x2 + b2, label=f"{l2} (fit, -a={-a2:.4f})", linewidth=2)

        x_min = min(x_min, np.log(dx_u2[0]))
        x_max = max(x_max, np.log(dx_u2[-1]))

        ax.set_xlim(x_min, x_max)
        ax.set_title("Effect of Skeletonization", fontsize=14)
        ax.set_xlabel("dx (base = e)", fontsize=12)
        ax.set_ylabel("boxcount (base = e)", fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        if show_plot:
            plt.show()

        result2 = -a2
        print(f"Data 1: -a = {result1:.6f}")
        print(f"Data 2: -a = {result2:.6f}")
        return fig, (result1, result2)

    ax.set_xlim(x_min, x_max)
    ax.set_title("Effect of Skeletonization", fontsize=14)
    ax.set_xlabel("dx (base = e)", fontsize=12)
    ax.set_ylabel("boxcount (base = e)", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    if show_plot:
        plt.show()

    print("-a = ", result1)
    return fig, result1


def _to_2d_scalar_for_cmap(img: np.ndarray) -> np.ndarray:
    """mpimg 読み込み結果を 2D スカラーにし、FIGURE_SCALAR_CMAP で表示可能にする。"""
    if img.ndim == 2:
        return np.asarray(img, dtype=np.float64)
    if img.ndim == 3 and img.shape[2] >= 3:
        return np.mean(img[..., :3], axis=2)
    return np.asarray(img[..., 0], dtype=np.float64)


def plot_image_grid(
    img_path: Path,
    step_x: int,
    step_y: int,
    title: str,
    show: bool = True,
) -> None:
    img = mpimg.imread(str(img_path))
    height, width = img.shape[0], img.shape[1]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(_to_2d_scalar_for_cmap(img), cmap=FIGURE_SCALAR_CMAP)
    for x in range(0, width, step_x):
        ax.axvline(x, color=GRID_VLINE_COLOR, linewidth=0.5)
    for y in range(0, height, step_y):
        ax.axhline(y, color=GRID_HLINE_COLOR, linewidth=0.5)
    ax.set_title(title)
    if show:
        plt.show()


def plot_image_grid_base_power(
    img_path: Path,
    base: float = 1.2,
    power: int = 23,
    *,
    save_path: Optional[Path] = None,
    show: bool = True,
) -> plt.Figure:
    """
    dx = int(base**power) ピクセルごとに縦（赤）・横（青）の直線を重ねる。
    ボックスカウントのスケール index power に対応する可視化用。
    """
    dx = int(base**power)
    img = mpimg.imread(str(img_path))
    height, width = img.shape[0], img.shape[1]

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(_to_2d_scalar_for_cmap(img), cmap=FIGURE_SCALAR_CMAP)
    for x in range(0, width, dx):
        ax.axvline(x, color=GRID_VLINE_COLOR, linewidth=0.5)
    for y in range(0, height, dx):
        ax.axhline(y, color=GRID_HLINE_COLOR, linewidth=0.5)
    ax.set_title(f"{base}**{power}-pixel increments")
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"保存しました: {save_path}")
    if show:
        plt.show()
    return fig


def run_boxcount_and_fit(
    image_path: Path,
    ranges: Iterable[tuple[int, int]],
    base: float,
    label_prefix: str,
    show_plot: bool,
    save_fig: Optional[Path] = None,
) -> tuple[list, list]:
    lst = box_scaler_preview(str(image_path), base=base, show_preview=show_plot)
    if lst == "error":
        raise ValueError(f"box_scaler_preview が失敗しました（二値化・前景なしなど）: {image_path}")
    _fig, results = user_defined_unique_multiple_ranges(
        List=lst,
        ranges=list(ranges),
        base=base,
        label_prefix=label_prefix,
        show_plot=show_plot,
    )
    if save_fig is not None:
        _fig.savefig(save_fig, dpi=150, bbox_inches="tight")
        print(f"回帰図を保存しました: {save_fig}")
    return lst, results


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    figure_dir = repo_root / "Result" / "SutureFractal_PaperFigure"
    archive_dir = figure_dir / "archive"
    figure_dir.mkdir(parents=True, exist_ok=True)
    archive_dir.mkdir(parents=True, exist_ok=True)

    parser = argparse.ArgumentParser(description="Sin skeleton / 縫合画像のフラクタル解析")
    parser.add_argument(
        "--sin-skeleton",
        type=Path,
        default=archive_dir / "u_sin_skeleton.png",
        help="細線化した sin 画像 PNG",
    )
    parser.add_argument(
        "--real-image",
        type=Path,
        default=None,
        help="実縫合画像（指定時のみ実画像の boxcount とフィットを実行）",
    )
    parser.add_argument("--base", type=float, default=1.2, help="box_scaler の base")
    parser.add_argument("--no-show", action="store_true", help="図を表示しない")
    parser.add_argument(
        "--save-regression",
        type=Path,
        default=None,
        help="sin 回帰直線図の保存先（省略時は archive/sin_regression_ranges.png）",
    )
    parser.add_argument(
        "--no-save-regression",
        action="store_true",
        help="回帰図をファイルに保存しない",
    )
    args = parser.parse_args()

    if args.no_show:
        plt.switch_backend("Agg")

    show = not args.no_show
    save_regression_path = (
        None
        if args.no_save_regression
        else (args.save_regression if args.save_regression is not None else archive_dir / "sin_regression_ranges.png")
    )

    if args.sin_skeleton.is_file():
        print("--- sin skeleton ---")
        run_boxcount_and_fit(
            args.sin_skeleton,
            ranges=SIN_SKELETON_RANGES,
            base=args.base,
            label_prefix="sin",
            show_plot=show,
            save_fig=save_regression_path,
        )
    else:
        print(f"スキップ: 細線化 PNG がありません（先に sin_wave_builder.py を実行）: {args.sin_skeleton}")

    if args.real_image is not None:
        if not args.real_image.is_file():
            print(f"エラー: 実画像がありません: {args.real_image}")
            return
        print("--- real suture ---")
        run_boxcount_and_fit(
            args.real_image,
            ranges=[(2, 10), (10, 20), (0, 30), (20, 30)],
            base=args.base,
            label_prefix="real",
            show_plot=show,
        )

    if show:
        if args.sin_skeleton.is_file():
            print("--- grid overlay (sin, step 18) ---")
            plot_image_grid(args.sin_skeleton, 18, 18, "sin skeleton: 18px grid")

        if args.real_image is not None:
            print("--- grid overlay (real, step 5) ---")
            plot_image_grid(args.real_image, 5, 5, "real: 5px grid")
            print("--- grid overlay (real, step 50) ---")
            plot_image_grid(args.real_image, 50, 50, "real: 50px grid")


if __name__ == "__main__":
    main()
