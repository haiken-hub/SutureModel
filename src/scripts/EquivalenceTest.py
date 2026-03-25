# Converted from notebook: EquivalenceTest.ipynb
# Kernel: python3 - .venv


from pathlib import Path

# In[1]:
import pandas as pd
import numpy as np
from scipy import stats
import os

def tost_equivalence_test(group1, group2, equivalence_margin, alpha=0.05):
    """
    Two One-Sided Tests (TOST) 同等性検定
    
    Parameters:
    -----------
    group1, group2 : array-like
        比較する2つのグループのデータ
    equivalence_margin : float
        同等性の許容範囲（Δ）
    alpha : float
        有意水準（デフォルト: 0.05）
    
    Returns:
    --------
    dict : 検定結果
    """
    # 基本統計量
    n1, n2 = len(group1), len(group2)
    mean1, mean2 = np.mean(group1), np.mean(group2)
    std1, std2 = np.std(group1, ddof=1), np.std(group2, ddof=1)
    
    # 平均の差
    mean_diff = mean1 - mean2
    
    # Welchのt検定の標準誤差
    se_diff = np.sqrt((std1**2 / n1) + (std2**2 / n2))
    
    # 自由度（Welch-Satterthwaite equation）
    df = ((std1**2 / n1) + (std2**2 / n2))**2 / ((std1**2 / n1)**2 / (n1 - 1) + (std2**2 / n2)**2 / (n2 - 1))
    
    # TOST検定の2つの片側検定
    # H1: μ1 - μ2 > -Δ (下側境界)
    t1 = (mean_diff - (-equivalence_margin)) / se_diff
    p1 = 1 - stats.t.cdf(t1, df)
    
    # H2: μ1 - μ2 < Δ (上側境界)
    t2 = (mean_diff - equivalence_margin) / se_diff
    p2 = stats.t.cdf(t2, df)
    
    # 同等性の判定（両方の片側検定が有意なら同等）
    is_equivalent = (p1 < alpha) and (p2 < alpha)
    
    # 90%信頼区間（TOST検定では90%信頼区間を使用）
    t_critical = stats.t.ppf(1 - alpha, df)
    ci_lower = mean_diff - t_critical * se_diff
    ci_upper = mean_diff + t_critical * se_diff
    
    return {
        'mean_diff': mean_diff,
        'equivalence_margin': equivalence_margin,
        't1': t1,
        't2': t2,
        'p1': p1,
        'p2': p2,
        'max_p': max(p1, p2),  # より保守的なp値
        'is_equivalent': is_equivalent,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'df': df,
        'se_diff': se_diff,
        'n1': n1,
        'n2': n2,
        'mean1': mean1,
        'mean2': mean2,
        'std1': std1,
        'std2': std2
    }

# データの読み込み
BASE_DIR = Path(__file__).resolve().parent
RESULT_ROOT = BASE_DIR / "Result"
path_num = RESULT_ROOT / 'Paper_all_images_FD_detailed.csv'
df_detailed = pd.read_csv(path_num)

# RealSutureのデータを抽出
real_suture_fd = df_detailed[df_detailed['Model'] == 'RealSuture']['Fractal_Dimension']

# RealSuture以外のモデルを取得
other_models = df_detailed[df_detailed['Model'] != 'RealSuture']['Model'].unique()

print("=" * 100)
print("TOST同等性検定: 各モデルとRealSutureのフラクタル次元の同等性検定")
print("=" * 100)

# 同等性の許容範囲を固定値で設定
equivalence_margins = [0.05, 0.03]

print("使用する同等性許容範囲:")
for i, margin in enumerate(equivalence_margins):
    print(f"  {i+1}. Δ = {margin:.4f}")
print("=" * 100)

# 各許容範囲での検定結果を保存
all_results = []

for margin in equivalence_margins:
    print(f"\n【同等性許容範囲: Δ = {margin:.4f}】")
    print("-" * 80)
    
    margin_results = []
    
    for model_name in other_models:
        model_fd = df_detailed[df_detailed['Model'] == model_name]['Fractal_Dimension']
        
        # TOST同等性検定を実行
        result = tost_equivalence_test(real_suture_fd, model_fd, margin)
        
        # 結果を記録
        result_dict = {
            'equivalence_margin': margin,
            'model_name': model_name,
            'mean_diff': result['mean_diff'],
            't1': result['t1'],
            't2': result['t2'],
            'p1': result['p1'],
            'p2': result['p2'],
            'max_p': result['max_p'],
            'is_equivalent': result['is_equivalent'],
            'ci_lower': result['ci_lower'],
            'ci_upper': result['ci_upper'],
            'real_suture_mean': result['mean1'],
            'model_mean': result['mean2'],
            'real_suture_std': result['std1'],
            'model_std': result['std2'],
            'n_real': result['n1'],
            'n_model': result['n2']
        }
        
        margin_results.append(result_dict)
        all_results.append(result_dict)
        
        # 結果表示
        status = "同等" if result['is_equivalent'] else "非同等"
        print(f"{model_name:20s}: {status:4s} | "
              f"平均差={result['mean_diff']:7.4f} | "
              f"p1={result['p1']:.4f}, p2={result['p2']:.4f} | "
              f"90%CI=[{result['ci_lower']:.4f}, {result['ci_upper']:.4f}]")

# 結果をDataFrameに変換
results_df = pd.DataFrame(all_results)

# サマリー統計
print("\n" + "=" * 100)
print("【検定結果サマリー】")
print("=" * 100)

for margin in equivalence_margins:
    margin_data = results_df[results_df['equivalence_margin'] == margin]
    equivalent_count = sum(margin_data['is_equivalent'])
    total_count = len(margin_data)
    
    print(f"\n同等性許容範囲 Δ = {margin:.4f}:")
    print(f"  同等と判定されたモデル: {equivalent_count} / {total_count}")
    
    if equivalent_count > 0:
        equivalent_models = margin_data[margin_data['is_equivalent']]['model_name'].tolist()
        print(f"  同等モデル: {', '.join(equivalent_models)}")

# 結果をCSVファイルに保存
result_dir = RESULT_ROOT / 'Result_Data'
os.makedirs(result_dir, exist_ok=True)
output_path = result_dir / 'TOST_equivalence_test_results.csv'
results_df.to_csv(output_path, index=False, encoding='utf-8-sig')
print(f"\n詳細結果を保存しました: {output_path}")

# 推奨事項
print("\n" + "=" * 100)
print("【解釈と推奨事項】")
print("=" * 100)
print("1. TOST同等性検定では、90%信頼区間が[-Δ, Δ]の範囲内に完全に含まれる場合に同等と判定")
print("2. より厳しい許容範囲（小さいΔ）では同等と判定されにくい")
print("3. 論文では、適切な許容範囲の選択理由を明記することが重要")
print("4. 一般的には、臨床的または実用的に意味のある差の範囲を許容範囲として設定")
