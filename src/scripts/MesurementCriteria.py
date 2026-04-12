"""測定基準（スケルトン化・スケールレンジ）のフラクタル解析プロットを PDF 出力する。

元ノートブック: Notebooks/20260412_MesurementCriteria.ipynb

依存: ScalingFractalTools（requirements.txt）、numpy、matplotlib

出力先: Result/SutureFractal_PaperFigure/
  論文用（Gaussian デモの mc_gaussian_*.pdf）はルート。
  その他の mc_*.pdf は archive/ へ保存。

実行例:
  python src/scripts/MesurementCriteria.py           # 全モデル一括（既定）
  python src/scripts/MesurementCriteria.py gaussian   # Gaussian デモのみ
  python src/scripts/MesurementCriteria.py real       # 実縫合画像デモのみ
  python src/scripts/MesurementCriteria.py all        # 上記を順に実行
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ScalingFractalTools as SFT

# 一括処理で共通（モデル名の並びを固定）
BATCH_MODELS: list[dict[str, str]] = [
    {
        "category": "DualStageDesign",
        "name": "GivenPattern_DualStage",
        "low_prefix": "GP_image",
        "skeleton_prefix": "GP_skeleton",
    },
    {
        "category": "DualStageDesign",
        "name": "TimeDependentKernel_DualStage",
        "low_prefix": "TDK_image",
        "skeleton_prefix": "TDK_skeleton",
    },
    {
        "category": "KernelDesign",
        "name": "Gaussian_Kernel",
        "low_prefix": "Gaussian_image",
        "skeleton_prefix": "Gaussian_skeleton",
    },
    {
        "category": "KernelDesign",
        "name": "Step_Kernel",
        "low_prefix": "Step_image",
        "skeleton_prefix": "Step_skeleton",
    },
    {
        "category": "ParameterDesign",
        "name": "ABS_Parameter",
        "low_prefix": "ABS_image",
        "skeleton_prefix": "ABS_skeleton",
    },
    {
        "category": "ParameterDesign",
        "name": "LowPass_Parameter",
        "low_prefix": "LowPass_image",
        "skeleton_prefix": "LowPass_skeleton",
    },
    {
        "category": "ParameterDesign",
        "name": "Sin_Parameter",
        "low_prefix": "Sin_image",
        "skeleton_prefix": "Sin_skeleton",
    },
]


def user_defined_unique_multiple_ranges(List, ranges, base=1.2, label_prefix=None, ax=None, show_plot=True, colors=None):
    """
    同じデータセットに対して、複数の範囲（lowerlimit, upperlimit）で回帰直線を計算し、同一プロットに表示
    
    Parameters:
    -----------
    List : list
        データセット
    ranges : list of tuples
        [(lowerlimit1, upperlimit1), (lowerlimit2, upperlimit2), ...] の形式
    base : float
        ベース値（デフォルト: 1.2）
    label_prefix : str, optional
        ラベルのプレフィックス（例: "Range"）
    ax : matplotlib.axes.Axes, optional
        既存のAxesオブジェクト（指定しない場合は新規作成）
    show_plot : bool, optional
        プロットを表示するか（デフォルト: True）
    colors : list, optional
        各範囲の色のリスト（指定しない場合は自動選択）
    
    Returns:
    --------
    fig : matplotlib.figure.Figure
        Figureオブジェクト
    results : list
        各範囲のフラクタル次元（-a）のリスト
    """
    # Figure/Axisの作成
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    else:
        fig = ax.figure
    
    # 色の設定
    if colors is None:
        import matplotlib.cm as cm
        try:
            color_map = matplotlib.colormaps["tab10"]
        except (AttributeError, KeyError):
            color_map = cm.get_cmap("tab10")
        colors = [color_map(i) for i in range(len(ranges))]
    
    # 最初に全データの点列を1回だけプロット（全範囲をカバーする範囲を使用）
    # 全範囲をカバーする最小のlowerlimitと最大のupperlimitを取得
    min_lower = min([r[0] for r in ranges])
    max_upper = max([r[1] for r in ranges])
    
    # 全データの点列をプロット（1回のみ）
    box_all = np.array(List[min_lower:max_upper])
    dx_raw_all = np.array([int(base**(i+min_lower)) for i in range(len(box_all))])
    
    # 重複する整数スケールを統合
    dx_u_all = np.unique(dx_raw_all)
    N_u_all = []
    for d in dx_u_all:
        vals = box_all[dx_raw_all == d]
        N_u_all.append(np.mean(vals))
    dx_u_all = dx_u_all.astype(float)
    N_u_all = np.array(N_u_all, dtype=float)
    
    # 点列をプロット（1回のみ）
    x_all = np.log(dx_u_all)
    y_all = np.log(N_u_all)
    ax.scatter(x_all, y_all, label='Data points', alpha=0.6, color='gray', s=50, zorder=1)
    
    results = []
    x_min_all = []
    x_max_all = []
    
    # 各範囲に対して回帰直線のみをプロット
    for idx, (lowerlimit, upperlimit) in enumerate(ranges):
        # データの処理
        box = np.array(List[lowerlimit:upperlimit])
        dx_raw = np.array([int(base**(i+lowerlimit)) for i in range(len(box))])

        # 重複する整数スケールを統合（mean/median）
        dx_u = np.unique(dx_raw)
        N_u = []
        for d in dx_u:
            vals = box[dx_raw == d]
            N_u.append(np.mean(vals))
        dx_u = dx_u.astype(float)
        N_u = np.array(N_u, dtype=float)

        # 回帰
        x = np.log(dx_u)
        y = np.log(N_u)
        a, b = np.polyfit(x, y, 1)
        
        # ラベルの設定
        if label_prefix is None:
            label_prefix = 'Range'
        label = f'{label_prefix} [{lowerlimit}:{upperlimit}]'
        
        # 回帰直線のみをプロット（点列は既に表示済み）
        ax.plot(x, a*x + b, label=f'{label} (fit, -a={-a:.4f})', 
               linewidth=2.5, color=colors[idx], linestyle='-', zorder=2)
        
        # x軸の範囲を記録
        x_min_all.append(np.log(dx_u[0]))
        x_max_all.append(np.log(dx_u[-1]))
        
        results.append(-a)
        print(f"{label}: -a = {-a:.6f}")
    
    # x軸の範囲を設定
    x_min = min(x_min_all)
    x_max = max(x_max_all)
    ax.set_xlim(x_min, x_max)
    
    ax.set_title('Effect of Scale Range', fontsize=14)
    ax.set_xlabel('dx (base = e)', fontsize=12)
    ax.set_ylabel('boxcount (base = e)', fontsize=12)
    ax.legend(fontsize=9, loc='best')
    ax.grid(True, alpha=0.3)
    
    if show_plot:
        plt.show()
    
    return fig, results


def user_defined_unique(lowerlimit, upperlimit, List, base=1.2, List2=None, label1=None, label2=None, ax=None, show_plot=True):
    """
    フラクタル次元を計算し、回帰プロットを表示

    Parameters:
    -----------
    lowerlimit : int
        下限インデックス
    upperlimit : int
        上限インデックス
    List : list
        最初のデータセット
    base : float
        ベース値（デフォルト: 1.2）
    List2 : list, optional
        2つ目のデータセット（同時プロット用）
    label1 : str, optional
        最初のデータセットのラベル
    label2 : str, optional
        2つ目のデータセットのラベル
    ax : matplotlib.axes.Axes, optional
        既存のAxesオブジェクト（指定しない場合は新規作成）
    show_plot : bool, optional
        プロットを表示するか（デフォルト: True）

    Returns:
    --------
    fig : matplotlib.figure.Figure
        Figureオブジェクト
    result : float or tuple
        フラクタル次元（-a）または（result1, result2）のタプル
    """
    # Figure/Axisの作成
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    else:
        fig = ax.figure

    # 最初のデータセットの処理
    box = np.array(List[lowerlimit:upperlimit])
    dx_raw = np.array([int(base**(i+lowerlimit)) for i in range(len(box))])

    # 重複する整数スケールを統合（mean/median）
    dx_u = np.unique(dx_raw)
    N_u = []
    for d in dx_u:
        vals = box[dx_raw == d]
        # 重複するスケールに対応するボックスカウントの平均値を取る
        N_u.append(np.mean(vals))
    dx_u = dx_u.astype(float)
    N_u = np.array(N_u, dtype=float)

    # 回帰
    x = np.log(dx_u)
    y = np.log(N_u)
    a, b = np.polyfit(x, y, 1)

    # プロット（最初のデータセット）
    if label1 is None:
        label1 = 'Data 1'
    ax.scatter(x, y, label=f'{label1} (scatter)', alpha=0.7)
    ax.plot(x, a*x + b, label=f'{label1} (fit, -a={-a:.4f})', linewidth=2)

    # x軸の範囲を設定（最初のデータセットに基づく）
    x_min = np.log(dx_u[0])
    x_max = np.log(dx_u[-1])

    result1 = -a

    # 2つ目のデータセットがある場合
    if List2 is not None:
        box2 = np.array(List2[lowerlimit:upperlimit])
        dx_raw2 = np.array([int(base**(i+lowerlimit)) for i in range(len(box2))])

        # 重複する整数スケールを統合
        dx_u2 = np.unique(dx_raw2)
        N_u2 = []
        for d in dx_u2:
            vals2 = box2[dx_raw2 == d]
            N_u2.append(np.mean(vals2))
        dx_u2 = dx_u2.astype(float)
        N_u2 = np.array(N_u2, dtype=float)

        # 回帰（2つ目のデータセット）
        x2 = np.log(dx_u2)
        y2 = np.log(N_u2)
        a2, b2 = np.polyfit(x2, y2, 1)

        # プロット（2つ目のデータセット）
        if label2 is None:
            label2 = 'Data 2'
        ax.scatter(x2, y2, label=f'{label2} (scatter)', alpha=0.7)
        ax.plot(x2, a2*x2 + b2, label=f'{label2} (fit, -a={-a2:.4f})', linewidth=2)

        # x軸の範囲を両方のデータセットに合わせて調整
        x_min = min(x_min, np.log(dx_u2[0]))
        x_max = max(x_max, np.log(dx_u2[-1]))

        ax.set_xlim(x_min, x_max)
        ax.set_title('Effect of Skeletonization', fontsize=14)
        ax.set_xlabel('dx (base = e)', fontsize=12)
        ax.set_ylabel('boxcount (base = e)', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        if show_plot:
            plt.show()

        result2 = -a2
        print(f"Data 1: -a = {result1:.6f}")
        print(f"Data 2: -a = {result2:.6f}")
        return fig, (result1, result2)

    ax.set_xlim(x_min, x_max)
    ax.set_title('Effect of Skeletonization', fontsize=14)
    ax.set_xlabel('dx (base = e)', fontsize=12)
    ax.set_ylabel('boxcount (base = e)', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    if show_plot:
        plt.show()
    
    print("-a = ", result1)
    return fig, result1


def _ensure_dirs(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)


def run_gaussian_demo(result_root: Path, output_dir: Path, *, show_plot: bool = False) -> None:
    """Gaussian Kernel の Low / Skeleton 例で 2 種類の PDF を保存。"""
    img_path1 = str(
        result_root / "KernelDesign" / "Gaussian_Kernel" / "LowImage" / "Gaussian_image_0.png"
    )
    img_path2 = str(
        result_root
        / "KernelDesign"
        / "Gaussian_Kernel"
        / "SkeletonizeImage"
        / "Gaussian_skeleton_0.png"
    )
    list_suture_path1 = SFT.box_scaler_preview(img_path1, base=1.2)
    list_suture_path2 = SFT.box_scaler_preview(img_path2, base=1.2)

    fig, _results = user_defined_unique(
        0,
        30,
        List=list_suture_path1,
        base=1.2,
        List2=list_suture_path2,
        label1="Raw Image",
        label2="Skeletonized Image",
        show_plot=show_plot,
    )
    out = output_dir / "mc_gaussian_skeletonization_effect.pdf"
    plt.figure(fig.number)
    plt.tight_layout()
    fig.savefig(out, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"保存: {out}")

    ranges = [(0, 20), (0, 30), (20, 30)]
    fig, results = user_defined_unique_multiple_ranges(
        List=list_suture_path2,
        ranges=ranges,
        base=1.2,
        label_prefix="Skeletonized",
        show_plot=show_plot,
    )
    out_scale = output_dir / "mc_gaussian_scale_range_multirange.pdf"
    plt.figure(fig.number)
    plt.tight_layout()
    fig.savefig(out_scale, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"保存: {out_scale}")
    for range_val, result in zip(ranges, results):
        print(f"  範囲 {range_val[0]}-{range_val[1]}: {result:.6f}")


def run_real_image_demo(repo_root: Path, output_dir: Path, *, show_plot: bool = False) -> None:
    """AllLambda_PNG の代表画像（FDMesure の RealSuture 入力と同じセット）でスケールレンジ PDF を保存。"""
    img_path2 = str(repo_root / "AllLambda_PNG" / "2469.png")
    list_suture_path2 = SFT.box_scaler_preview(img_path2, base=1.2)
    ranges = [(0, 20), (0, 30), (20, 30)]
    fig, results = user_defined_unique_multiple_ranges(
        List=list_suture_path2,
        ranges=ranges,
        base=1.2,
        label_prefix="Skeletonized",
        show_plot=show_plot,
    )
    out = output_dir / "mc_real_image_scale_range_multirange.pdf"
    plt.figure(fig.number)
    plt.tight_layout()
    fig.savefig(out, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"保存: {out}")
    for range_val, result in zip(ranges, results):
        print(f"  範囲 {range_val[0]}-{range_val[1]}: {result:.6f}")


def run_batch(result_root: Path, output_dir: Path, *, show_plot: bool = False) -> None:
    """全モデルについてスケルトン比較・スケールレンジの PDF を保存。"""
    ranges = [(0, 20), (0, 30), (20, 30)]

    for model in BATCH_MODELS:
        print(f"\n{'='*60}")
        print(f"処理中: {model['category']} / {model['name']}")
        print(f"{'='*60}")
        low_image_path = (
            result_root / model["category"] / model["name"] / "LowImage" / f"{model['low_prefix']}_0.png"
        )
        skeleton_image_path = (
            result_root
            / model["category"]
            / model["name"]
            / "SkeletonizeImage"
            / f"{model['skeleton_prefix']}_0.png"
        )
        if not low_image_path.exists():
            print(f"警告: {low_image_path} が見つかりません。スキップ。")
            continue
        if not skeleton_image_path.exists():
            print(f"警告: {skeleton_image_path} が見つかりません。スキップ。")
            continue
        try:
            list_low = SFT.box_scaler_preview(str(low_image_path), base=1.2)
            list_skeleton = SFT.box_scaler_preview(str(skeleton_image_path), base=1.2)
            fig1, _r1 = user_defined_unique(
                0,
                30,
                List=list_low,
                base=1.2,
                List2=list_skeleton,
                label1="Raw Image",
                label2="Skeletonized Image",
                show_plot=show_plot,
            )
            safe = model["name"].replace("/", "_")
            out_skel = output_dir / f"mc_skeletonization_{safe}.pdf"
            plt.figure(fig1.number)
            plt.tight_layout()
            fig1.savefig(out_skel, format="pdf", bbox_inches="tight", dpi=300)
            plt.close(fig1)
            print(f"保存: {out_skel}")

            fig2, _r2 = user_defined_unique_multiple_ranges(
                List=list_skeleton,
                ranges=ranges,
                base=1.2,
                label_prefix="Skeletonized",
                show_plot=show_plot,
            )
            out_scale = output_dir / f"mc_scale_range_{safe}.pdf"
            plt.figure(fig2.number)
            plt.tight_layout()
            fig2.savefig(out_scale, format="pdf", bbox_inches="tight", dpi=300)
            plt.close(fig2)
            print(f"保存: {out_scale}")
        except Exception as e:
            print(f"エラー: {model['name']}: {e}")
    print(f"\n{'='*60}\n batch 完了\n{'='*60}")


def main() -> None:
    parser = argparse.ArgumentParser(description="測定基準プロット（MesurementCriteria）の PDF 出力")
    parser.add_argument(
        "mode",
        nargs="?",
        default="batch",
        choices=("batch", "gaussian", "real", "all"),
        help="batch=全モデル, gaussian=Gaussianデモ, real=実画像デモ, all=順実行",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    result_root = repo_root / "Result"
    output_dir = result_root / "SutureFractal_PaperFigure"
    archive_dir = output_dir / "archive"
    _ensure_dirs(output_dir)
    _ensure_dirs(archive_dir)
    show_plot = False

    if args.mode == "gaussian":
        run_gaussian_demo(result_root, output_dir, show_plot=show_plot)
    elif args.mode == "real":
        run_real_image_demo(repo_root, archive_dir, show_plot=show_plot)
    elif args.mode == "all":
        run_gaussian_demo(result_root, output_dir, show_plot=show_plot)
        run_real_image_demo(repo_root, archive_dir, show_plot=show_plot)
        run_batch(result_root, archive_dir, show_plot=show_plot)
    else:
        run_batch(result_root, archive_dir, show_plot=show_plot)


if __name__ == "__main__":
    main()
