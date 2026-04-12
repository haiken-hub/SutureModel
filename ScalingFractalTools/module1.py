# Copyright (C) <year> <name of author>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

from __future__ import annotations

import os
from typing import List, Tuple, Union

from matplotlib.figure import Figure

from .figure_style import FIGURE_SCALAR_CMAP

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PreviewResult = Union[List[int], str]


def _to_gray_2d(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] >= 1:
        return arr[:, :, 0]
    raise ValueError(f"expected 2D or HWC image array, got shape {arr.shape}")


def _threshold_from_array(image: np.ndarray, *, mode: str) -> np.ndarray:
    """Return uint8 binary-ish image (0 / 255) consistent with previous behavior."""
    image = _to_gray_2d(image)
    lx, ly = image.shape

    if mode == "npy":
        _, thresholded = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        total = float(np.mean(thresholded))
        center = float(
            np.mean(
                thresholded[
                    int(lx / 3) : 2 * int(lx / 3),
                    int(ly / 3) : 2 * int(ly / 3),
                ]
            )
        )
        if total > center:
            thresholded = 255 - thresholded
    elif mode == "raster":
        _, thresholded = cv2.threshold(image, 128, 255, cv2.THRESH_BINARY)
    else:
        raise ValueError(mode)

    return thresholded


def _load_thresholded(file_path: str) -> Union[np.ndarray, str]:
    _, ext = os.path.splitext(file_path.lower())

    if ext == ".npy":
        try:
            raw = np.load(file_path)
        except OSError:
            return "error"
        try:
            thresholded = _threshold_from_array(raw, mode="npy")
        except ValueError:
            return "error"
    elif ext in (".jpg", ".jpeg", ".png", ".gif", ".tif", ".tiff"):
        try:
            with Image.open(file_path) as im:
                if im.mode in ("L", "1"):
                    arr = np.array(im)
                else:
                    arr = np.array(im.convert("RGB"))
        except OSError:
            return "error"
        if arr.ndim == 2:
            pass
        elif arr.ndim == 3 and arr.shape[2] in (3, 4):
            arr = arr[:, :, 0]
        else:
            return "error"
        thresholded = _threshold_from_array(arr, mode="raster")
    else:
        return "error"

    t = ((thresholded > 0.3) * 255).astype(np.uint8)
    if int(t.max()) < 254:
        return "error"
    return thresholded


def box_count_histogram_2d(
    pixels: np.ndarray,
    lx: int,
    ly: int,
    dx: int,
) -> Tuple[np.ndarray, int]:
    """
    各ボックスサイズ dx における 2D ヒストグラム格子 H を計算する。
    `box_scaler_preview` / `_box_counts_from_pixels` と同一の
    ``np.histogramdd(..., bins=(np.arange(0, lx, dx), np.arange(0, ly, dx)))`` を用いる。

    Parameters
    ----------
    pixels : ndarray, shape (N, 2)
        前景ピクセル座標（行, 列）＝ ``np.argwhere(thresholded > 0)`` と同じ並び。
    lx, ly : int
        画像サイズ（thresholded.shape と一致）。
    dx : int
        ボックス辺長（``int(base**i)``）。

    Returns
    -------
    h : ndarray
        各ボックス内のピクセル数（占有率可視化は ``h > 0``）。
    n_occupied : int
        占有ボックス数 ``np.sum(h > 0)``（ボックスカウント列の要素と一致）。
    """
    if dx < 1:
        raise ValueError("dx must be >= 1")
    h, _edges = np.histogramdd(
        pixels,
        bins=(np.arange(0, lx, dx), np.arange(0, ly, dx)),
    )
    return h, int(np.sum(h > 0))


def box_scaler_preview_histogram_multipanel(
    file_path: str,
    base: float = 1.2,
) -> Union[Tuple[List[int], Figure], str]:
    """
    旧 ``box_scaler_preview(show)`` と同様に、各スケールの histogramdd 格子 ``H`` を
    5 列グリッドの ``imshow(H)`` でまとめた Figure を返す（ボックスカウント列も同時計算）。

    読み込み・二値化は ``_load_thresholded``（``box_scaler_preview`` と同一）。
    各パネルは ``dx < min(lx,ly)`` のときのみ描画（従来実装どおり）。
    """
    thresholded = _load_thresholded(file_path)
    if isinstance(thresholded, str):
        return thresholded

    lx, ly = thresholded.shape
    pixels = np.argwhere(thresholded > 0)
    if pixels.size == 0:
        return "error"

    d_l = min(lx, ly)
    if d_l < 1 or base <= 1:
        return "error"

    num_scales = int(np.log(d_l) / np.log(base))
    num_rows = (num_scales + 4) // 5
    _fig, axs = plt.subplots(num_rows, 5, figsize=(13, 22))
    axs = np.atleast_2d(axs)
    for ax in axs.flat:
        ax.axis("off")

    boxcount_list: List[int] = []
    for i in range(num_scales):
        dx = int(base**i)
        if dx < 1:
            continue
        h, n_occ = box_count_histogram_2d(pixels, lx, ly, dx)
        boxcount_list.append(n_occ)
        if dx < d_l:
            axs[i // 5, i % 5].imshow(h, cmap=FIGURE_SCALAR_CMAP)
            axs[i // 5, i % 5].set_title(str(i))

    return boxcount_list, _fig


def _box_counts_from_pixels(
    pixels: np.ndarray, lx: int, ly: int, base: float, show_preview: bool
) -> PreviewResult:
    if pixels.size == 0:
        return "error"

    d_l = min(lx, ly)
    if d_l < 1 or base <= 1:
        return "error"

    num_scales = int(np.log(d_l) / np.log(base))
    num_rows = (num_scales + 4) // 5
    axs = None
    if show_preview:
        _, axs = plt.subplots(num_rows, 5, figsize=(13, 22))
        for ax in axs.flat:
            ax.axis("off")

    boxcount_list: List[int] = []
    for i in range(num_scales):
        dx = int(base**i)
        if dx < 1:
            continue
        h, n_occ = box_count_histogram_2d(pixels, lx, ly, dx)
        boxcount_list.append(n_occ)
        if show_preview and axs is not None and dx < d_l:
            r, c = i // 5, i % 5
            axs[r, c].imshow(h, cmap=FIGURE_SCALAR_CMAP)
            axs[r, c].set_title(str(i))

    if show_preview:
        plt.tight_layout()
        plt.show()

    return boxcount_list


def box_scaler_preview(file_path: str, base: float = 1.2, show_preview: bool = False) -> PreviewResult:
    """
    画像または .npy からボックスカウント列を返す。

    Parameters
    ----------
    file_path : str
        入力パス（.npy または一般的なラスタ形式）。
    base : float
        スケールの底（従来どおり 1.2）。
    show_preview : bool
        True のときのみヒストグラムグリッドを表示（バッチ処理では False 推奨）。
    """
    thresholded = _load_thresholded(file_path)
    if isinstance(thresholded, str):
        return thresholded

    lx, ly = thresholded.shape
    pixels = np.argwhere(thresholded > 0)
    return _box_counts_from_pixels(pixels, lx, ly, base, show_preview)


def user_defined_box_dim(lowerlimit: int, upperlimit: int, List: List[int], base: float = 1.2) -> float:
    """ボックスカウント列の部分区間で log–log 回帰し、フラクタル次元推定値（-傾き）を返す。"""
    boxcount_list = List[lowerlimit:upperlimit]
    if len(boxcount_list) < 2:
        raise ValueError("need at least two box counts for regression")

    dx_list = [base ** (i + lowerlimit) for i in range(len(boxcount_list))]
    x = np.log(dx_list)
    y = np.log(np.asarray(boxcount_list, dtype=float))
    a, b = np.polyfit(x, y, 1)

    plt.scatter(x, y, label="data")
    xf = np.linspace(float(x[0]), float(x[-1]), 1000)
    plt.plot(xf, a * xf + b, label=f"fit (D ≈ {-a:.4f})")
    plt.xlim(float(x[0]), float(x[-1]))
    plt.title("Confirmation of fractal nature")
    plt.xlabel("ln(dx)")
    plt.ylabel("ln(box count)")
    plt.legend()
    plt.show()

    return float(-a)
