"""論文用 Figure 2 / 3（カーネル断面・パラメータ場）の PNG / PDF を生成する。

元ノートブック: Notebooks/20260412_Figure2and3.ipynb

出力先: Result/SutureFractal_PaperFigure/（接頭辞 20260412_fig23_）

入力 .npy（任意）:
  Result/DualStage設計/GivenPattern_DualStage/Sin_List.npy
  Result/Kernel設計/Gaussian_Kernel/Kernel_result_Gaussian.npy
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    output_dir = repo_root / "Result" / "SutureFractal_PaperFigure"
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- ステップカーネル ---
    kernel_step = np.zeros((512, 512))
    for x in range(512):
        for y in range(512):
            kernel_step[x, y] = (x - 512 // 2) ** 2 + (y - 512 // 2) ** 2 < (13.8) ** 2

    plt.figure()
    plt.plot(np.arange(-100, 100, 1), kernel_step[256 - 100 : 256 + 100, 256])
    plt.ylabel("$K(x,0)$")
    plt.xlabel("$x$")
    plt.title("Step Kernel")
    plt.savefig(
        output_dir / "20260412_fig23_kernel_step_profile.png",
        bbox_inches="tight",
        pad_inches=0,
    )
    plt.close()

    plt.figure()
    plt.imshow(kernel_step)
    plt.axis("off")
    plt.savefig(
        output_dir / "20260412_fig23_kernel_step_heatmap.png",
        bbox_inches="tight",
        pad_inches=0,
    )
    plt.close()

    # --- ガウシアンカーネル（断面用 k_phys） ---
    k_phys = np.zeros((512, 512))
    dx = 0.5
    w1 = 0.006
    l1 = 8
    w2 = 0
    l2 = 1

    for x in range(512):
        for y in range(512):
            r2 = (dx * (x - 512 // 2)) ** 2 + (dx * (y - 512 // 2)) ** 2
            k_phys[x, y] = w1 * np.exp(-r2 / (l1 * l1)) + w2 * np.exp(-r2 / (l2 * l2))

    plt.figure()
    plt.plot(np.arange(-100, 100, 1), k_phys[256 - 100 : 256 + 100, 256])
    plt.ylabel("$K(x,0)$")
    plt.xlabel("$x$")
    plt.title("Gaussian Kernel")
    plt.savefig(
        output_dir / "20260412_fig23_kernel_gaussian_profile.png",
        bbox_inches="tight",
        pad_inches=0,
    )
    plt.close()

    # --- メキシカンハット ---
    k_phys_M = np.zeros((512, 512))
    w1_m = 0.006
    l1_m = 8
    w2_m = -0.001
    l2_m = 16

    for x in range(512):
        for y in range(512):
            r2 = (dx * (x - 512 // 2)) ** 2 + (dx * (y - 512 // 2)) ** 2
            k_phys_M[x, y] = w1_m * np.exp(-r2 / (l1_m * l1_m)) + w2_m * np.exp(
                -r2 / (l2_m * l2_m)
            )

    plt.figure()
    plt.plot(np.arange(-100, 100, 1), k_phys_M[256 - 100 : 256 + 100, 256])
    plt.ylabel("$K(x,0)$")
    plt.xlabel("$x$")
    plt.title("Mexican Hat Kernel")
    plt.savefig(
        output_dir / "20260412_fig23_kernel_mexican_hat_profile.png",
        bbox_inches="tight",
        pad_inches=0,
    )
    plt.close()

    plt.figure()
    plt.imshow(k_phys_M)
    plt.axis("off")
    plt.savefig(
        output_dir / "20260412_fig23_kernel_mexican_hat_heatmap.png",
        bbox_inches="tight",
        pad_inches=0,
    )
    plt.close()

    # --- デュアルステージ断面 ---
    k_phys_D = np.zeros((512, 512))
    w1_d = 0.007
    l1_d = 6

    for x in range(512):
        for y in range(512):
            r2 = (dx * (x - 512 // 2)) ** 2 + (dx * (y - 512 // 2)) ** 2
            k_phys_D[x, y] = w1_d * np.exp(-r2 / (l1_d * l1_d))

    plt.figure()
    plt.plot(np.arange(-100, 100, 1), k_phys[256 - 100 : 256 + 100, 256])
    plt.plot(np.arange(-100, 100, 1), k_phys_D[256 - 100 : 256 + 100, 256])
    plt.ylabel("$K(x,0)$")
    plt.xlabel("$x$")
    plt.legend(["First Stage", "Second Stage"])
    plt.title("Dual Stage Kernel")
    plt.savefig(
        output_dir / "20260412_fig23_kernel_dual_stage_profile.png",
        bbox_inches="tight",
        pad_inches=0,
    )
    plt.close()

    # --- パラメータ場 ---
    n = 512
    f_base_abs = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            f_base_abs[i, j] = np.abs(j - n // 2) / 256

    plt.figure()
    plt.imshow(f_base_abs)
    plt.axis("off")
    plt.savefig(
        output_dir / "20260412_fig23_parameter_abs.png",
        bbox_inches="tight",
        pad_inches=0,
    )
    plt.close()

    f_base_sin = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            f_base_sin[i, j] = -np.cos(np.pi * (j - n // 2) / n) + 1.0

    plt.figure()
    plt.imshow(f_base_sin)
    plt.axis("off")
    plt.savefig(
        output_dir / "20260412_fig23_parameter_sin.png",
        bbox_inches="tight",
        pad_inches=0,
    )
    plt.close()

    np.random.seed(32)
    noise = np.random.randn(n, n)
    freq_noise = np.fft.fftshift(np.fft.fft2(noise))
    fx = np.linspace(-0.5, 0.5, n, endpoint=False)
    fy = np.linspace(-0.5, 0.5, n, endpoint=False)
    fx_grid, fy_grid = np.meshgrid(fx, fy)
    r_freq = np.sqrt(fx_grid**2 + fy_grid**2)
    cutoff = 0.02
    mask = (r_freq < cutoff).astype(float)
    filtered_freq = freq_noise * mask
    filtered_noise = np.fft.ifftshift(filtered_freq)
    lp_noise = np.fft.ifft2(filtered_noise).real
    lp_noise -= lp_noise.min()
    lp_noise /= lp_noise.max()

    plt.figure()
    plt.imshow(lp_noise)
    plt.axis("off")
    plt.savefig(
        output_dir / "20260412_fig23_parameter_lowpass.png",
        bbox_inches="tight",
        pad_inches=0,
    )
    plt.close()

    # --- .npy からの補助画像（ファイルが無い場合はスキップ） ---
    sin_list_path = (
        repo_root / "Result" / "DualStage設計" / "GivenPattern_DualStage" / "Sin_List.npy"
    )
    gaussian_npy_path = (
        repo_root / "Result" / "Kernel設計" / "Gaussian_Kernel" / "Kernel_result_Gaussian.npy"
    )

    if sin_list_path.is_file():
        import_dir = np.load(sin_list_path)
        plt.figure()
        plt.imshow(import_dir[0])
        plt.axis("off")
        plt.savefig(
            output_dir / "20260412_fig23_dualstage_given_pattern_sin.png",
            bbox_inches="tight",
            pad_inches=0,
        )
        plt.close()
    else:
        print(f"スキップ（ファイルなし）: {sin_list_path}")

    if gaussian_npy_path.is_file():
        import_dir = np.load(gaussian_npy_path)
        plt.figure()
        plt.imshow(import_dir[0][14])
        plt.axis("off")
        plt.savefig(
            output_dir / "20260412_fig23_dualstage_gaussian_kernel_timeslice.png",
            bbox_inches="tight",
            pad_inches=0,
        )
        plt.close()
    else:
        print(f"スキップ（ファイルなし）: {gaussian_npy_path}")

    # --- ガウシアン空間 2D・第 2 段 2D ---
    k_phys_2d = np.zeros((512, 512))
    for x in range(512):
        for y in range(512):
            r2 = (dx * (x - 512 // 2)) ** 2 + (dx * (y - 512 // 2)) ** 2
            k_phys_2d[x, y] = 0.006 * np.exp(-r2 / (8 * 8))

    plt.figure()
    plt.imshow(k_phys_2d)
    plt.axis("off")
    plt.savefig(
        output_dir / "20260412_fig23_kernel_gaussian_heatmap.png",
        bbox_inches="tight",
        pad_inches=0,
    )
    plt.close()

    k_phys_d2 = np.zeros((512, 512))
    for x in range(512):
        for y in range(512):
            r2 = (dx * (x - 512 // 2)) ** 2 + (dx * (y - 512 // 2)) ** 2
            k_phys_d2[x, y] = 0.007 * np.exp(-r2 / (6 * 6))

    plt.figure()
    plt.imshow(k_phys_d2)
    plt.axis("off")
    plt.savefig(
        output_dir / "20260412_fig23_dualstage_second_stage_kernel.png",
        bbox_inches="tight",
        pad_inches=0,
    )
    plt.close()

    parameter_abs = output_dir / "20260412_fig23_parameter_abs.png"
    parameter_sin = output_dir / "20260412_fig23_parameter_sin.png"
    parameter_lowpass = output_dir / "20260412_fig23_parameter_lowpass.png"

    # --- Figure 2: 4 カーネル断面 PDF ---
    profile_paths = [
        output_dir / "20260412_fig23_kernel_step_profile.png",
        output_dir / "20260412_fig23_kernel_gaussian_profile.png",
        output_dir / "20260412_fig23_kernel_mexican_hat_profile.png",
        output_dir / "20260412_fig23_kernel_dual_stage_profile.png",
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for i in range(4):
        img_arr = np.array(Image.open(profile_paths[i]))
        axes[i].imshow(img_arr)
        axes[i].axis("off")
    plt.tight_layout()
    plt.savefig(
        output_dir / "20260412_fig23_figure2_kernel_profiles.pdf",
        bbox_inches="tight",
        pad_inches=0,
        dpi=300,
        format="pdf",
    )
    plt.close()

    # --- Figure 3: パラメータ 3 枚 PDF ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    param_paths = [parameter_abs, parameter_sin, parameter_lowpass]
    param_titles = ["ABS Parameter", "Sin Parameter", "LowPass Parameter"]
    for i in range(3):
        img_arr = np.array(Image.open(param_paths[i]))
        axes[i].imshow(img_arr)
        axes[i].set_title(f"{param_titles[i]}", fontsize=12)
        axes[i].axis("off")
    plt.tight_layout()
    plt.savefig(
        output_dir / "20260412_fig23_figure3_parameter_fields.pdf",
        bbox_inches="tight",
        pad_inches=0,
        dpi=300,
        format="pdf",
    )
    plt.close()

    print(f"出力完了: {output_dir}")


if __name__ == "__main__":
    main()
