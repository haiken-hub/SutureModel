# Converted from notebook: Notebooks/DualStageDesign_GivenPattern.ipynb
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
DUAL_ROOT = RESULT_ROOT / "DualStageDesign"
os.makedirs(DUAL_ROOT, exist_ok=True)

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

# In[3]:
# 条件
n = 512
x0 = 5.0
seed = 32
dx = 0.5

Sin_List = []
for i in range(NUM_SAMPLES):
    u = np.zeros((n, n))
    print(i)
    for x in range(n):
        for y in range(n):
            y1 = 256 + 20 * np.sin(2 * np.pi * 2*x/256) - 5 + np.random.randint(-3, 3)
            y2 = 256 + 20 * np.sin(2 * np.pi * 2*x/256) + 5 + np.random.randint(-3, 3)
            if y1 < y <y2:
                u[x, y] = 1
    Sin_List.append(u)

gp_dir = DUAL_ROOT / 'GivenPattern_DualStage'
os.makedirs(gp_dir, exist_ok=True)

file_name = 'Sin_List.npy'
save_path = gp_dir / file_name

np.save(save_path, Sin_List)

# In[4]:
Sin_List = np.load(gp_dir / "Sin_List.npy")

DualStage_result_GP = []

for i in range(NUM_SAMPLES):
    print(str(i)+"枚目")
    history = af.allen_cahn_interface(
        n=512,
        dx=0.5,
        eps=1, tau=0.25, c0=0.33, c1=0.11,
        dt=0.25, nsteps=10000,
        list_parameter=(0.007, 6, 0, 1),   # (w1, l1, w2, l2)
        u0=Sin_List[i], seed=32, x0=5.0,
        show_plot=False,
        kernel=None,   # (n, n)
        F_base=None
    )
    # af.image_u(history)
    DualStage_result_GP.append(history)
    print("--------------------------------")

file_name = 'DualStage_result_GP.npy'
save_path = gp_dir / file_name

np.save(save_path, DualStage_result_GP)
