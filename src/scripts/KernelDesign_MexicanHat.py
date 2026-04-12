# Converted from notebook: Notebooks/KernelDesign_MexicanHat.ipynb
# Kernel: python3 - .venv


from pathlib import Path

# In[1]:
import numpy as np
import matplotlib.pyplot as plt
import NewAllenCahn as af
import os

# 結果保存用のベースディレクトリ
BASE_DIR = Path(__file__).resolve().parent
RESULT_ROOT = BASE_DIR / "Result"
KERNEL_ROOT = RESULT_ROOT / "KernelDesign"
os.makedirs(KERNEL_ROOT, exist_ok=True)

# 全サンプル数（AllLambda_PNG の PNG 枚数）
ALL_SAMPLES = len(list((BASE_DIR / "AllLambda_PNG").glob("*.png")))
if ALL_SAMPLES <= 0:
    raise FileNotFoundError("AllLambda_PNG に PNG が見つかりません。")

# 任意: 上限（環境変数 MAX_SAMPLES）
MAX_SAMPLES_RAW = os.environ.get("MAX_SAMPLES", "").strip()
MAX_SAMPLES = 0
if MAX_SAMPLES_RAW:
    try:
        MAX_SAMPLES = int(MAX_SAMPLES_RAW)
    except ValueError:
        raise ValueError(f"環境変数 MAX_SAMPLES が整数ではありません: {MAX_SAMPLES_RAW}")

NUM_SAMPLES = ALL_SAMPLES if MAX_SAMPLES <= 0 else min(ALL_SAMPLES, MAX_SAMPLES)
if MAX_SAMPLES > 0:
    print(f"[INFO] サンプル数を上限 {MAX_SAMPLES} にカットします（All={ALL_SAMPLES}, Use={NUM_SAMPLES}）")

# In[2]:
u0_initial_path = KERNEL_ROOT / 'u0_initial_List.npy'
u0_initial = np.load(u0_initial_path)

if len(u0_initial) < NUM_SAMPLES:
    raise ValueError(
        f"u0_initial_List.npy の長さが不足しています: len(u0_initial)={len(u0_initial)}, NUM_SAMPLES={NUM_SAMPLES}. "
        f"`KernelDesign_Gausian.py` を先に NUM_SAMPLES 分再実行してください。"
    )
u0_initial = u0_initial[:NUM_SAMPLES]

Kernel_result_MexicanHat = []

for i in range(NUM_SAMPLES):
    print(str(i)+"枚目")
    u0 = u0_initial[i]
    history = af.allen_cahn_interface(
        n=512,
        dx=0.5,
        eps=1, tau=0.25, c0=0.33, c1=0.11,
        dt=0.25, nsteps=10000,
        list_parameter=(0.006*1.18, 8, -0.001*1.18, 16),   # (w1, l1, w2, l2)
        u0=u0_initial[i], seed=32, x0=5.0,
        show_plot=False,
        kernel=None,   # (n, n)
        F_base=None
    )
    # af.image_u(history)
    Kernel_result_MexicanHat.append(history)
    print("--------------------------------")

mex_dir = KERNEL_ROOT / 'MexicanHat_Kernel'
os.makedirs(mex_dir, exist_ok=True)

file_name = 'Kernel_result_MexicanHat.npy'
save_path = mex_dir / file_name

np.save(save_path, Kernel_result_MexicanHat)
