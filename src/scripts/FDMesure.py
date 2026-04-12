# Converted from notebook: FDMesure.ipynb
# Kernel: python3 - .venv


# In[1]:
# NOTE:
# 元のノートブックにあった `!pip install ...` は、Pythonスクリプト実行時には SyntaxError になります。
# 依存ライブラリはあらかじめ `requirements.txt` 等でインストールしてから実行してください。

from pathlib import Path

# In[2]:
import numpy as np
import matplotlib.pyplot as plt

from skimage.morphology import skeletonize
import cv2
import os
import ScalingFractalTools as SFT

import ScalingFractalTools as SFT
import glob

import pandas as pd

# 結果保存用のベースディレクトリ
BASE_DIR = Path(__file__).resolve().parent
RESULT_ROOT = BASE_DIR / "Result"
KERNEL_ROOT = RESULT_ROOT / "KernelDesign"
PARAM_ROOT = RESULT_ROOT / "ParameterDesign"
DUAL_ROOT = RESULT_ROOT / "DualStageDesign"
os.makedirs(RESULT_ROOT, exist_ok=True)
os.makedirs(KERNEL_ROOT, exist_ok=True)
os.makedirs(PARAM_ROOT, exist_ok=True)
os.makedirs(DUAL_ROOT, exist_ok=True)

# 任意: 対象モデルのみ処理（例: TARGET_MODEL=RealSuture）
TARGET_MODEL = os.environ.get("TARGET_MODEL", "").strip()

MODEL_NAME_MAP = {}

# In[3]:
def user_defined_unique(lowerlimit, upperlimit, List, base=1.2, show_plot=False):
    box = np.array(List[lowerlimit:upperlimit])
    dx_raw = np.array([int(base**(i+lowerlimit)) for i in range(len(box))])

    # 重複する整数スケールを統合（mean/median）
    dx_u = np.unique(dx_raw)
    N_u = []
    for d in dx_u:
        vals = box[dx_raw == d]
        # 重複するスケールに対応するボックスカウントの平均値を取る
        N_u.append(np.mean(vals)) # ここでnp.array(vals)ではなく、代表値（平均値）を使用
    dx_u = dx_u.astype(float)
    N_u = np.array(N_u, dtype=float) # これによりN_uは1次元配列になる

    # 回帰
    x = np.log(dx_u); y = np.log(N_u)
    a, b = np.polyfit(x, y, 1)
    if show_plot:
        plt.scatter(x, y)
        plt.plot(x, a*x + b)
        plt.xlim(np.log(dx_u[0]), np.log(dx_u[-1]))
        plt.title('Confirmation of fractal nature')
        plt.xlabel('dx'+' base = '+str('e'))
        plt.ylabel('boxcount'+' base = '+str('e'))
        plt.legend()
        print("-a = ", -a)
    return -a

# In[4]:
output_csv_path = str(RESULT_ROOT / "Paper_Model_Statistics.csv")
# CSVファイルを空にする（ヘッダーのみを書き込む）
df_empty = pd.DataFrame(columns=['Model', 'Mean_Fractal_Dim', 'Std_Fractal_Dim'])
df_empty.to_csv(output_csv_path, index=False)
print(f"{output_csv_path} の内容を空にしました（ヘッダーのみ残存）。")

# In[5]:
output_csv_path = str(RESULT_ROOT / "Paper_all_images_FD_detailed.csv")
# CSVファイルを空にする（ヘッダーのみを書き込む）
df_empty = pd.DataFrame(columns=['Model', 'Image_File', 'Fractal_Dimension'])
df_empty.to_csv(output_csv_path, index=False)
print(f"{output_csv_path} の内容を空にしました（ヘッダーのみ残存）。")

# In[6]:
# 画像が保存されているディレクトリパス
Step_Kernel = str(KERNEL_ROOT / "Step_Kernel/SkeletonizeImage")
Gaussian_Kernel = str(KERNEL_ROOT / "Gaussian_Kernel/SkeletonizeImage")
MexicanHat_Kernel = str(KERNEL_ROOT / "MexicanHat_Kernel/SkeletonizeImage")

ABS_Parameter = str(PARAM_ROOT / "ABS_Parameter/SkeletonizeImage")
Sin_Parameter = str(PARAM_ROOT / "Sin_Parameter/SkeletonizeImage")
LowPass_Parameter = str(PARAM_ROOT / "LowPass_Parameter/SkeletonizeImage")

TDK_DualStage = str(DUAL_ROOT / "TimeDependentKernel_DualStage/SkeletonizeImage")
GP_DualStage = str(DUAL_ROOT / "GivenPattern_DualStage/SkeletonizeImage")

RealSuture = str(BASE_DIR / "AllLambda_PNG")

# RealSuture（= AllLambda_PNG）を二値化→skeletonize した画像の保存先
real_skeleton_dir = RESULT_ROOT / "AllLambda_PNG_skeleton"
os.makedirs(real_skeleton_dir, exist_ok=True)

image_List = [Step_Kernel, Gaussian_Kernel, MexicanHat_Kernel, ABS_Parameter, Sin_Parameter, LowPass_Parameter, TDK_DualStage, GP_DualStage, RealSuture]
MODEL_NAME_MAP = {
    Step_Kernel: "Kernel_Step",
    Gaussian_Kernel: "Kernel_Gaussian",
    MexicanHat_Kernel: "Kernel_MexicanHat",
    ABS_Parameter: "Parameter_ABS",
    Sin_Parameter: "Parameter_Sin",
    LowPass_Parameter: "Parameter_LowPass",
    TDK_DualStage: "DualStage_TimeDependentKernel",
    GP_DualStage: "DualStage_GivenPattern",
    RealSuture: "RealSuture",
}

# すべての画像のFD値を記録するためのリスト
all_images_data = []
model_stats_data = []

for image_dir in image_List:
    # 必要なら特定のモデルのみ処理
    if TARGET_MODEL == "RealSuture" and image_dir != RealSuture:
        continue

    # ディレクトリ内のすべてのPNGおよびTIF画像ファイルを取得し、ソートする
    png_files = glob.glob(os.path.join(image_dir, "*.png"))
    #tif_files = glob.glob(os.path.join(image_dir, "*.tif"))
    image_files = sorted(png_files) # + tif_files

    FD_List = []
    for img_path in image_files:
        
        # SFT.box_scaler_preview 関数はファイルパスを引数として受け取る
        img_for_fd = img_path
        if image_dir == RealSuture:
            # 二値化→skeletonize した画像を用いて FD 推定する
            proc_path = real_skeleton_dir / os.path.basename(img_path)
            if not proc_path.exists():
                gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if gray is None:
                    raise FileNotFoundError(f"画像の読み込みに失敗しました: {img_path}")

                # 二値化（Otsu）
                _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                binary_bool = binary > 0

                # skeletonize
                skel = skeletonize(binary_bool)
                if skel.sum() == 0:
                    # 前景/背景が反転している可能性があるためのフォールバック
                    skel = skeletonize(~binary_bool)

                cv2.imwrite(str(proc_path), (skel.astype(np.uint8) * 255))

            img_for_fd = str(proc_path)

        List_suture = SFT.box_scaler_preview(img_for_fd, base=1.2)
        FD = user_defined_unique(0, 26, List_suture, 1.2, show_plot=False)

        FD_List.append(FD)
        model_name = MODEL_NAME_MAP.get(image_dir, f'{image_dir}')
        
        # 各画像の詳細情報を記録
        all_images_data.append({
            'Model': model_name,
            'Image_File': os.path.basename(img_path),
            'Fractal_Dimension': FD
        })

    if len(FD_List) == 0:
        continue

    average_fd_Step = np.mean(FD_List)
    standard_fd_Step = np.std(FD_List)

    model_name = MODEL_NAME_MAP.get(image_dir, f'{image_dir}')
    model_stats_data.append({
        'Model': model_name,
        'Mean_Fractal_Dim': average_fd_Step,
        'Std_Fractal_Dim': standard_fd_Step
    })

    print(f"'{model_name}' モデルのフラクタル次元統計を集計しました。")

# すべての画像の詳細なFD値をCSVファイルとして保存
detailed_output_path = RESULT_ROOT / "Paper_all_images_FD_detailed.csv"
df_detailed = pd.DataFrame(all_images_data)
df_detailed.to_csv(detailed_output_path, index=False)

output_csv_path = RESULT_ROOT / "Paper_Model_Statistics.csv"
df_stats = pd.DataFrame(model_stats_data)
df_stats.to_csv(output_csv_path, index=False)

print(f"\nモデル統計を {output_csv_path} に保存しました。")
print(f"\nすべての画像のFD値詳細を {detailed_output_path} に保存しました。")
print(f"合計 {len(all_images_data)} 枚の画像を処理しました。")
