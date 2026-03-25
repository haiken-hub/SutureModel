import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

def allen_cahn_interface(
    n=256,
    dx=0.5,
    eps=1, tau=1/4, c0=0.33, c1=0.11,
    dt=1, nsteps=20000,
    list_parameter=(0.006, 8, 0, 1),   # (w1, l1, w2, l2)
    u0=None, seed=32, x0=4.0,
    show_plot=False,
    kernel=None,   # (n, n)
    F_base=None    # (n, n)
):
    w1, l1, w2, l2 = list_parameter

    # ---- 出力スナップショット ----
    n_output = 25
    steps_per_output = max(1, nsteps // (n_output - 1))
    u_hist = np.zeros((n_output, n, n), dtype=float)

    # ---- F_base ----
    if F_base is None:
        F_base = np.zeros((n, n), dtype=float)
    else:
        if F_base.shape != (n, n):
            raise ValueError("F_base の shape は (n, n) である必要があります。")
        F_base = F_base.astype(float)

    # ---- 初期条件を u_hist[0] に作成 ----
    if u0 is not None:
        if u0.shape != (n, n):
            raise ValueError("u0 は (n, n) である必要があります。")
        u_hist[0] = u0.astype(float)
    else:
        rng = np.random.default_rng(seed)
        for x in range(n):
            for y in range(n):
                if (y - n//2)**2 < (x0/dx/2)**2 + rng.integers(-10, 10):
                    u_hist[0, x, y] = 1.0

    if show_plot:
        plt.imshow(u_hist[0], origin="lower", vmin=0, vmax=1)
        plt.title("Initial u")
        plt.colorbar()

    # ---- 陰解法 I - αΔ ----
    alpha = c0 * c0 / tau / (dx * dx) * dt
    ku = np.zeros((n, n))
    ku[0, 0] = 1 + 4 * alpha
    ku[1, 0] = -alpha
    ku[-1, 0] = -alpha
    ku[0, 1] = -alpha
    ku[0, -1] = -alpha

    kuhat = np.fft.rfft2(ku)
    kuhat_inverse = 1.0 / kuhat

    # ---- 非局所カーネル（物理空間）----
    if kernel is not None:
        if kernel.shape != (n, n):
            raise ValueError("kernel の shape は (n, n) である必要があります。")
        k_phys = kernel.astype(float)
    else:
        k_phys = np.zeros((n, n))
        for x in range(n):
            for y in range(n):
                r2 = (dx * (x - n//2))**2 + (dx * (y - n//2))**2
                k_phys[x, y] = (
                    w1 * np.exp(-r2 / (l1 * l1))
                    + w2 * np.exp(-r2 / (l2 * l2))
                )

    if show_plot:
        plt.imshow(k_phys, origin="lower")
        plt.title("Kernel K (physical space)")
        plt.colorbar()

    # ---- FFT 用カーネル ----
    k = np.roll(k_phys, (-n//2, -n//2), axis=(0, 1))
    khat = np.fft.rfft2(k)

    # ---- base_sum（物理空間）----
    uo = np.zeros((n, n))
    for x in range(n):
        for y in range(n):
            if (y - n//2)**2 < (x0/dx/2)**2:
                uo[x, y] = 1.0
    base_sum = np.sum(uo * k_phys) * dx * dx
    print("base_sum:", base_sum)
    
    # ---- 係数 ----
    a = 1.0 / (eps**2 * tau)
    gamma = eps * c1 / (c0 * np.sqrt(2))

    beta = None
    current_step = 0

    # ---- 時間発展（u_hist[t] を直接更新）----
    for t in tqdm(range(n_output - 1)):
        for _ in range(steps_per_output):
            # 非局所項 beta = K * u
            uhat = np.fft.rfft2(u_hist[t])
            beta = np.fft.irfft2(khat * uhat) * dx * dx

            # 反応項（F_base を 1 行で追加）
            u_hist[t] += dt * (
                a * u_hist[t] * (1 - u_hist[t])
                * (u_hist[t] - 0.5
                   + gamma * ((-beta + base_sum) / (dx*dx) + F_base))
            )

            # 拡散項（陰解法）
            uhat = np.fft.rfft2(u_hist[t])
            u_hist[t] = np.fft.irfft2(uhat * kuhat_inverse)
            
            # ★ 数値安定用のガード ★
            #u_hist[t] = np.clip(u_hist[t], 0.0, 1.0)

            current_step += 1
            if current_step >= nsteps:
                break

        # この時点の状態を次のスナップショットにコピー
        u_hist[t + 1] = u_hist[t].copy()

        if current_step >= nsteps:
            break

    return u_hist
def image_u(u_hist):
    fig, axes = plt.subplots(5, 5, figsize=(12, 12))  # 5行5列のサブプロット

    for i in range(25):
        row = i // 5
        col = i % 5
        axes[row, col].imshow(u_hist[i], vmin=0, vmax=1)
        axes[row, col].axis('off')  # 枠線や目盛りを消す場合

    plt.tight_layout()
    
    return