# Converted from notebook: ShowImage.ipynb
# Kernel: python3 - .venv


from pathlib import Path

# In[1]:
import pandas as pd
import matplotlib.pyplot as plt
import os

BASE_DIR = Path(__file__).resolve().parent
RESULT_ROOT = BASE_DIR / "Result"
os.makedirs(RESULT_ROOT, exist_ok=True)

FD_date = pd.read_csv(RESULT_ROOT / 'Paper_Model_Statistics.csv')

# FD_dateデータフレームから必要な列を抽出します。
categories = FD_date['Model']
means = FD_date['Mean_Fractal_Dim']
std_devs = FD_date['Std_Fractal_Dim']

# グラフの作成
fig, ax = plt.subplots(figsize=(10, 6))

# グループごとに色を定義
# 3, 2, 3, 1 の順で色を割り当てます
colors = ['skyblue', 'lightcoral', 'lightgreen', 'gold'] # 各グループに割り当てる色

# 各棒に割り当てる色のリストを作成
bar_colors = []
bar_colors.extend([colors[0]] * 3) # 最初の3つ
bar_colors.extend([colors[1]] * 3) # 次の2つ
bar_colors.extend([colors[2]] * 2) # 次の3つ
bar_colors.extend([colors[3]] * 1) # 最後の1つ

# 棒グラフの描画（平均値）とエラーバー（標準偏差）
# capsizeはエラーバーのキャップのサイズ、colorは棒の色、edgecolorは棒の境界線の色
# 指示「Stdの値を棒グラフに反映したい」について：
# 既に `yerr=std_devs` を指定することで、標準偏差 (Std) の値がエラーバーとして棒グラフに反映されています。
# 例えば、"Step"モデルの標準偏差は0.018、"Gaussian"モデルは0.031、"Mexcian"モデルは0.012として表示されます。
# 既に `yerr=std_devs` を指定することで、標準偏差 (Std) の値がエラーバーとして棒グラフに反映されています。
ax.bar(categories, means, yerr=std_devs, capsize=5, color=bar_colors, edgecolor='black')

# タイトルとラベルの設定
#ax.set_title('モデルごとの平均値と標準偏差', fontsize=16)
#ax.set_xlabel('モデル', fontsize=12)
ax.set_ylabel('Fractal Dimension', fontsize=12)

# Y軸の表示範囲を0.95〜1.25に設定
ax.set_ylim(0.95, 1.25)

# X軸のラベルを回転させる（カテゴリ名が長い場合に見やすくするため）
plt.xticks(rotation=45, ha='right')

# グリッドの表示（Y軸のみ）
ax.grid(axis='y', linestyle='--', alpha=0.7)

# 凡例は色のグループ分けを反映しないため、ここでは表示しない
# 必要であれば、各グループの凡例を別途作成する必要があります。
# ax.legend()

# レイアウトの調整
plt.tight_layout()

# グラフの保存（画面には表示しない）
fig_dir = RESULT_ROOT / "SutureFractal_PaperFigure"
os.makedirs(fig_dir, exist_ok=True)
plt.savefig(fig_dir / '2025_PaperResult.pdf')
