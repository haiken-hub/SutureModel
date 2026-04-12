"""
各モデルの skeleton 画像を 3x3 でまとめた論文用図を出力する。

前提: ImageSave.py で各 SkeletonizeImage が生成済み、
      FDMesure.py で Result/AllLambda_PNG_skeleton/ が生成済みであること。
出力: Result/SutureFractal_PaperFigure/PerModelFigure.pdf
"""
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import os

from ScalingFractalTools.figure_style import FIGURE_SCALAR_CMAP

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = REPO_ROOT / "Result"
KERNEL_ROOT = RESULT_ROOT / "KernelDesign"
PARAM_ROOT = RESULT_ROOT / "ParameterDesign"
DUAL_ROOT = RESULT_ROOT / "DualStageDesign"


def _to_gray_for_display(img):
    """RGB の場合は平均してグレースケール表示用にする。"""
    if getattr(img, "ndim", 0) == 3 and img.shape[2] >= 3:
        return np.mean(img[..., :3], axis=2)
    return img


def main() -> None:
    fig_root = RESULT_ROOT / "SutureFractal_PaperFigure"
    os.makedirs(fig_root, exist_ok=True)

    # PerModelFigure は各モデルとも skeleton_0.png を使用する
    step_idx = 0
    gaussian_idx = 0
    mexicanhat_idx = 0
    abs_idx = 0
    sin_idx = 0
    lowpass_idx = 0
    tdk_idx = 0
    gp_idx = 0

    per_model_paths = [
        (KERNEL_ROOT / f"Step_Kernel/SkeletonizeImage/Step_skeleton_{step_idx}.png", "Kernel_Step"),
        (KERNEL_ROOT / f"Gaussian_Kernel/SkeletonizeImage/Gaussian_skeleton_{gaussian_idx}.png", "Kernel_Gaussian"),
        (KERNEL_ROOT / f"MexicanHat_Kernel/SkeletonizeImage/MexicanHat_skeleton_{mexicanhat_idx}.png", "Kernel_MexicanHat"),
        (PARAM_ROOT / f"ABS_Parameter/SkeletonizeImage/ABS_skeleton_{abs_idx}.png", "Parameter_ABS"),
        (PARAM_ROOT / f"Sin_Parameter/SkeletonizeImage/Sin_skeleton_{sin_idx}.png", "Parameter_Sin"),
        (PARAM_ROOT / f"LowPass_Parameter/SkeletonizeImage/LowPass_skeleton_{lowpass_idx}.png", "Parameter_LowPass"),
        (DUAL_ROOT / f"TimeDependentKernel_DualStage/SkeletonizeImage/TDK_skeleton_{tdk_idx}.png", "DualStage_TimeDependentKernel"),
        (DUAL_ROOT / f"GivenPattern_DualStage/SkeletonizeImage/GP_skeleton_{gp_idx}.png", "DualStage_GivenPattern"),
        (RESULT_ROOT / "AllLambda_PNG_skeleton/2469.png", "RealSuture"),
    ]

    images = []
    for pth, _ in per_model_paths:
        if not pth.exists():
            raise FileNotFoundError(f"画像が見つかりません: {pth}")
        images.append(_to_gray_for_display(mpimg.imread(str(pth))))

    titles = [t for _, t in per_model_paths]

    fig, axes = plt.subplots(3, 3, figsize=(8, 8))
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i], cmap=FIGURE_SCALAR_CMAP)
        ax.set_title(titles[i], fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    out_path = fig_root / "PerModelFigure.pdf"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close("all")
    print(f"保存しました: {out_path}")


if __name__ == "__main__":
    main()
