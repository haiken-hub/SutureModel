"""
論文用ラスタ図を PDF にする際、グレー／実質グレー（R≈G≈B）を FIGURE_SCALAR_CMAP で疑似カラー化する共通処理。

ScalingFractalTools パッケージ本体は import しない（cv2 等の重い依存を避ける）。

PNG → PDF の推奨経路:
  1. Pillow で読み、疑似カラー化して PDF 保存（要 Pillow + matplotlib）
  2. ImportError 時は Matplotlib のみでラスタ PDF
  3. それも不可で macOS なら sips（※ 疑似カラーは適用されない）
"""

from __future__ import annotations

import functools
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_figure_scalar_cmap() -> str:
    path = REPO_ROOT / "ScalingFractalTools" / "figure_style.py"
    spec = importlib.util.spec_from_file_location("_suture_figure_style", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load figure style: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return str(mod.FIGURE_SCALAR_CMAP)


FIGURE_SCALAR_CMAP = load_figure_scalar_cmap()


@functools.lru_cache(maxsize=32)
def _colormap_by_name(name: str):
    import matplotlib

    if hasattr(matplotlib, "colormaps"):
        return matplotlib.colormaps[name]
    import matplotlib.pyplot as plt

    return plt.get_cmap(name)


def is_effectively_grayscale_rgb(arr: np.ndarray) -> bool:
    """shape (H,W,3+) の uint8 または 0–1 float が実質モノクロ（R≈G≈B）か。"""
    if arr.ndim != 3 or arr.shape[2] < 3:
        return True
    x = arr[..., :3].astype(np.float64)
    atol = 2.0 if np.nanmax(x) > 1.5 else (2.0 / 255.0)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    return bool(
        np.nanmax(np.abs(r - g)) <= atol
        and np.nanmax(np.abs(g - b)) <= atol
        and np.nanmax(np.abs(r - b)) <= atol
    )


def scalar_to_rgb_pil_image(scalar: np.ndarray, cmap_name: str | None = None):
    """2D float を正規化しカラーマップで RGB の PIL Image に。"""
    from PIL import Image

    name = cmap_name or FIGURE_SCALAR_CMAP
    lo, hi = float(np.nanmin(scalar)), float(np.nanmax(scalar))
    if hi <= lo:
        norm = np.zeros_like(scalar, dtype=np.float64)
    else:
        norm = (scalar - lo) / (hi - lo)
    cmap = _colormap_by_name(name)
    rgb = (cmap(norm)[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb, "RGB")


def pil_to_unified_rgb_image(im):
    """開いた PIL 画像を、真カラーはそのまま／グレーは疑似カラー RGB の PIL Image に。"""
    from PIL import Image

    if im.mode == "RGBA":
        background = Image.new("RGB", im.size, (255, 255, 255))
        background.paste(im, mask=im.split()[3])
        im = background
    elif im.mode == "P":
        im = im.convert("RGB")
    elif im.mode in ("L", "1"):
        return scalar_to_rgb_pil_image(np.asarray(im, dtype=np.float64))

    arr = np.asarray(im)
    if arr.ndim == 2:
        return scalar_to_rgb_pil_image(arr.astype(np.float64))

    if arr.ndim == 3 and arr.shape[2] >= 3:
        if is_effectively_grayscale_rgb(arr):
            lum = np.mean(arr[..., :3].astype(np.float64), axis=2)
            return scalar_to_rgb_pil_image(lum)
        return Image.fromarray(np.clip(arr[..., :3], 0, 255).astype(np.uint8), "RGB")

    return scalar_to_rgb_pil_image(arr[..., 0].astype(np.float64))


def save_png_as_color_aware_pdf(png_path: Path, pdf_path: Path, *, resolution: float = 150.0) -> None:
    """PNG を開き、実質グレーなら cmap 適用後に PDF 保存（Pillow + matplotlib が必要）。"""
    from PIL import Image

    im = Image.open(png_path)
    rgb = pil_to_unified_rgb_image(im)
    rgb.save(pdf_path, "PDF", resolution=resolution)


def matplotlib_save_png_as_color_aware_pdf(png_path: Path, pdf_path: Path) -> None:
    """Matplotlib のみで PNG を読み、実質グレーは cmap 付きで PDF 化。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt

    img = mpimg.imread(str(png_path))
    h, w = img.shape[0], img.shape[1]
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ndim = getattr(img, "ndim", 0)
    if ndim == 2:
        ax.imshow(img, cmap=FIGURE_SCALAR_CMAP)
    elif ndim == 3 and img.shape[2] >= 3:
        if is_effectively_grayscale_rgb(img):
            gray = np.mean(img[..., :3], axis=2)
            ax.imshow(gray, cmap=FIGURE_SCALAR_CMAP)
        else:
            ax.imshow(img)
    else:
        ax.imshow(img[..., 0], cmap=FIGURE_SCALAR_CMAP)
    ax.axis("off")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def save_png_as_pdf_with_fallbacks(
    png_path: Path, pdf_path: Path, *, resolution: float = 150.0
) -> None:
    """
    PNG を PDF へ。優先: Pillow 経路の疑似カラー → Matplotlib ラスタ → macOS sips。
    いずれも ImportError のときだけ次へ進む。
    """
    try:
        save_png_as_color_aware_pdf(png_path, pdf_path, resolution=resolution)
        return
    except ImportError:
        pass
    try:
        matplotlib_save_png_as_color_aware_pdf(png_path, pdf_path)
        return
    except ImportError:
        pass
    if sys.platform == "darwin":
        subprocess.run(
            ["sips", "-s", "format", "pdf", str(png_path), "--out", str(pdf_path)],
            check=True,
            capture_output=True,
        )
        return
    raise RuntimeError(
        "PNG→PDF には Pillow と matplotlib、または matplotlib、または macOS の sips が必要です。"
    ) from None
