# Converted from notebook: ImageSave.ipynb
# Kernel: python3 - .venv

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import os
from skimage.morphology import skeletonize

# 結果保存用のベースディレクトリ
BASE_DIR = Path(__file__).resolve().parent
RESULT_ROOT = BASE_DIR / "Result"
KERNEL_ROOT = RESULT_ROOT / "KernelDesign"
PARAM_ROOT = RESULT_ROOT / "ParameterDesign"
DUAL_ROOT = RESULT_ROOT / "DualStageDesign"
os.makedirs(KERNEL_ROOT, exist_ok=True)
os.makedirs(PARAM_ROOT, exist_ok=True)
os.makedirs(DUAL_ROOT, exist_ok=True)

# スナップ番号はここで一元管理
SNAPSHOT_INDEX = {
    "Step": 9,
    "Gaussian": 24,
    "MexicanHat": 9,
    "ABS": 19,
    "Sin": 19,
    "LowPass": 10,
    "GP": 10,
    "TDK": 7,
}

# モデルごとのI/O定義
MODEL_CONFIGS = [
    {
        "key": "Step",
        "result_path": KERNEL_ROOT / "Step_Kernel/Kernel_result_Step.npy",
        "low_dir": KERNEL_ROOT / "Step_Kernel/LowImage",
        "sk_dir": KERNEL_ROOT / "Step_Kernel/SkeletonizeImage",
        "image_prefix": "Step_image_",
        "skeleton_prefix": "Step_skeleton_",
    },
    {
        "key": "Gaussian",
        "result_path": KERNEL_ROOT / "Gaussian_Kernel/Kernel_result_Gaussian.npy",
        "low_dir": KERNEL_ROOT / "Gaussian_Kernel/LowImage",
        "sk_dir": KERNEL_ROOT / "Gaussian_Kernel/SkeletonizeImage",
        "image_prefix": "Gaussian_image_",
        "skeleton_prefix": "Gaussian_skeleton_",
    },
    {
        "key": "MexicanHat",
        "result_path": KERNEL_ROOT / "MexicanHat_Kernel/Kernel_result_MexicanHat.npy",
        "low_dir": KERNEL_ROOT / "MexicanHat_Kernel/LowImage",
        "sk_dir": KERNEL_ROOT / "MexicanHat_Kernel/SkeletonizeImage",
        "image_prefix": "MexicanHat_image_",
        "skeleton_prefix": "MexicanHat_skeleton_",
    },
    {
        "key": "ABS",
        "result_path": PARAM_ROOT / "ABS_Parameter/Parameter_result_ABS.npy",
        "low_dir": PARAM_ROOT / "ABS_Parameter/LowImage",
        "sk_dir": PARAM_ROOT / "ABS_Parameter/SkeletonizeImage",
        "image_prefix": "ABS_image_",
        "skeleton_prefix": "ABS_skeleton_",
    },
    {
        "key": "Sin",
        "result_path": PARAM_ROOT / "Sin_Parameter/Parameter_result_Sin.npy",
        "low_dir": PARAM_ROOT / "Sin_Parameter/LowImage",
        "sk_dir": PARAM_ROOT / "Sin_Parameter/SkeletonizeImage",
        "image_prefix": "Sin_image_",
        "skeleton_prefix": "Sin_skeleton_",
    },
    {
        "key": "LowPass",
        "result_path": PARAM_ROOT / "LowPass_Parameter/Parameter_result_LowPass.npy",
        "low_dir": PARAM_ROOT / "LowPass_Parameter/LowImage",
        "sk_dir": PARAM_ROOT / "LowPass_Parameter/SkeletonizeImage",
        "image_prefix": "LowPass_image_",
        "skeleton_prefix": "LowPass_skeleton_",
    },
    {
        "key": "GP",
        "result_path": DUAL_ROOT / "GivenPattern_DualStage/DualStage_result_GP.npy",
        "low_dir": DUAL_ROOT / "GivenPattern_DualStage/LowImage",
        "sk_dir": DUAL_ROOT / "GivenPattern_DualStage/SkeletonizeImage",
        "image_prefix": "GP_image_",
        "skeleton_prefix": "GP_skeleton_",
    },
    {
        "key": "TDK",
        "result_path": DUAL_ROOT / "TimeDependentKernel_DualStage/DualStage_result_TDK.npy",
        "low_dir": DUAL_ROOT / "TimeDependentKernel_DualStage/LowImage",
        "sk_dir": DUAL_ROOT / "TimeDependentKernel_DualStage/SkeletonizeImage",
        "image_prefix": "TDK_image_",
        "skeleton_prefix": "TDK_skeleton_",
    },
]


def to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3 and image.shape[2] == 3:
        return np.mean(image, axis=2)
    return image


def process_model(config: dict) -> None:
    result = np.load(config["result_path"])
    snapshot_idx = SNAPSHOT_INDEX[config["key"]]

    os.makedirs(config["low_dir"], exist_ok=True)
    os.makedirs(config["sk_dir"], exist_ok=True)

    for i in range(len(result)):
        if snapshot_idx >= len(result[i]):
            raise IndexError(
                f'{config["key"]}: snapshot index {snapshot_idx} is out of bounds '
                f"(time length={len(result[i])}, sample={i})"
            )

        image = result[i][snapshot_idx]
        gray_image = to_grayscale(image)

        image_path = config["low_dir"] / f'{config["image_prefix"]}{i}.png'
        plt.imsave(image_path, gray_image, cmap="gray")

        binary_image = gray_image > 0.5
        skeleton = skeletonize(binary_image)
        skeleton_path = config["sk_dir"] / f'{config["skeleton_prefix"]}{i}.png'
        plt.imsave(skeleton_path, skeleton, cmap="gray")


for model_config in MODEL_CONFIGS:
    process_model(model_config)
