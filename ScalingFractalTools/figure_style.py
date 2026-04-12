"""
論文用図でスカラー画像（ボックス格子・スケルトン等）を表示するときの統一スタイル。

各スクリプト・module1 の imshow はここで指定するカラーマップ／線色を参照する。
"""

# 2D スカラー（ヒストグラム格子 H、グレー画像の濃淡など）の共通カラーマップ
FIGURE_SCALAR_CMAP = "viridis"

# グリッド重ね描きの線色（sin 波グリッドなど）
GRID_VLINE_COLOR = "#D62728"
GRID_HLINE_COLOR = "#1F77B4"
