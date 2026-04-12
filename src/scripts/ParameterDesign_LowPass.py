# Converted from notebook: Notebooks/ParameterDesign_LowPass.ipynb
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
PARAM_ROOT = RESULT_ROOT / "ParameterDesign"
os.makedirs(KERNEL_ROOT, exist_ok=True)
os.makedirs(PARAM_ROOT, exist_ok=True)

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
n = 512
F_base_LowPass=np.zeros((n,n))

# 512x512のLowPassNoiseを作成
# ホワイトノイズを生成し、フーリエドメインで低周波フィルタをかける
np.random.seed(32)
noise = np.random.randn(n, n)

# フーリエ変換
freq_noise = np.fft.fft2(noise)
freq_noise = np.fft.fftshift(freq_noise)

# 低周波のみパスするサークル型マスクを作成
fx = np.linspace(-0.5, 0.5, n, endpoint=False)
fy = np.linspace(-0.5, 0.5, n, endpoint=False)
FX, FY = np.meshgrid(fx, fy)
R = np.sqrt(FX**2 + FY**2)
cutoff = 0.02 # カットオフ周波数
mask = (R < cutoff).astype(float)

# マスク適用
filtered_freq = freq_noise * mask

# 逆フーリエ変換
filtered_noise = np.fft.ifftshift(filtered_freq)
lp_noise = np.fft.ifft2(filtered_noise).real

# 0-1にスケーリング
lp_noise -= lp_noise.min()
lp_noise /= lp_noise.max()

F_base_LowPass = lp_noise

        
plt.imshow(F_base_LowPass)

# In[4]:
u0_initial_path = KERNEL_ROOT / 'u0_initial_List.npy'
u0_initial = np.load(u0_initial_path)

if len(u0_initial) != NUM_SAMPLES:
    if len(u0_initial) < NUM_SAMPLES:
        raise ValueError(
            f"u0_initial_List.npy の長さが不足しています: len(u0_initial)={len(u0_initial)}, NUM_SAMPLES={NUM_SAMPLES}. "
            f"`KernelDesign_Gausian.py` を先に NUM_SAMPLES 分再実行してください。"
        )
    u0_initial = u0_initial[:NUM_SAMPLES]

Parameter_result_LowPass = []

for i in range(NUM_SAMPLES):
    print(str(i)+"枚目")
    u0 = u0_initial[i]
    history = af.allen_cahn_interface(
        n=512,
        dx=0.5,
        eps=1, tau=0.25, c0=0.33, c1=0.11,
        dt=0.25, nsteps=10000,
        list_parameter=(0.006, 8, 0, 1),   # (w1, l1, w2, l2)
        u0=u0_initial[i], seed=32, x0=5.0,
        show_plot=False,
        kernel=None,   # (n, n)
        F_base=F_base_LowPass*0.1
    )
    # af.image_u(history)
    Parameter_result_LowPass.append(history)
    print("--------------------------------")

lowpass_dir = PARAM_ROOT / 'LowPass_Parameter'
os.makedirs(lowpass_dir, exist_ok=True)

file_name = 'Parameter_result_LowPass.npy'
save_path = lowpass_dir / file_name

np.save(save_path, Parameter_result_LowPass)
