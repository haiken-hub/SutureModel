# SutureModel

縫合画像に対する数値実験、フラクタル次元の推定、および論文用図表の生成をまとめたリポジトリです。

## 前提

- **Python 3.10 以上**（`pyproject.toml` の指定に合わせる）
- コマンド例は **リポジトリのルート**（この README があるディレクトリ）をカレントディレクトリにして実行することを想定しています

## セットアップ

```bash
cd /path/to/SutureModel
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

同梱の **`ScalingFractalTools`** は、`requirements.txt` 末尾の **`-e .`** によりルートの `pyproject.toml` から editable インストールされます。

## よく使うコマンド

仮想環境を有効化したうえで、ルートから次を実行します。

| 目的 | コマンド |
|------|----------|
| モデル系スクリプトの一括実行 | `python src/scripts/run_all_models.py` |
| 論文 Figure 2/3（カーネル・パラメータ場） | `python src/scripts/KernelAndParameterShape.py` |
| 測定基準図（スケルトン化・スケールレンジ） | `python src/scripts/MesurementCriteria.py` |

`run_all_models.py` は内部で `python3` を呼び出すため、**activate してから**実行すると、PATH 上の `python3` が `.venv` のものになります。

### オプション: 一括実行のサンプル数上限

```bash
python src/scripts/run_all_models.py --max-samples 20
```

各子スクリプトへ環境変数 `MAX_SAMPLES` が渡されます（対応しているスクリプトのみ有効）。

---

## 論文用 Figure 2 / 3

```bash
python src/scripts/KernelAndParameterShape.py
```

| 項目 | 内容 |
|------|------|
| 出力先 | 論文用 PDF（`kp_figure2_kernel_profiles.pdf`, `kp_figure3_parameter_fields.pdf`）は `Result/SutureFractal_PaperFigure/` ルート。中間 PNG（`kp_*.png`）は `archive/` |
| 元ノートブック | [Notebooks/20260412_Figure2and3.ipynb](Notebooks/20260412_Figure2and3.ipynb) |
| 任意入力 | `Result/DualStageDesign/.../Sin_List.npy`、`Result/KernelDesign/Gaussian_Kernel/Kernel_result_Gaussian.npy` など。無い場合は該当出力をスキップ |

---

## 論文用 PNG → PDF（疑似カラー）

スカラー画像や実質グレー（R≈G≈B）の PNG を PDF にするとき、**そのままでは白黒 PDF** になりがちです。本リポジトリでは共通モジュール **`src/scripts/paper_figure_pdf_color.py`** が、チャンネル差が小さい画素を **`ScalingFractalTools/figure_style.py` の `FIGURE_SCALAR_CMAP`**（既定は `viridis`）で正規化・疑似カラー化してから PDF に書き出します。

| コマンド | 出力の例 |
|----------|-----------|
| `python src/scripts/export_png_to_pdf.py` | `sin_regression_ranges.pdf`、`u_sin_skeleton_grid_dx_int_1p2_pow23.pdf`、`gaussian_skeleton_0_box_scaler_preview_multipanel.pdf`（`archive/` の対応 PNG から） |
| `python src/scripts/export_gaussian_kernel_images_to_pdf.py` | `Gaussian_Kernel_LowImage_0.pdf`、`Gaussian_Kernel_Skeleton_0.pdf`（`Result/KernelDesign/...` の代表 PNG から） |

**フォールバック順**（いずれも `ImportError` のときだけ次へ進む）: Pillow＋matplotlib による PDF 化 → Matplotlib のみでラスタ PDF → macOS の `sips`（※ 最終手段では疑似カラーはかかりません）。

**ヒント:** サンドボックスや権限の制限で Matplotlib のフォントキャッシュが書けない場合は、書き込み可能なディレクトリを指定できます（例: `export MPLCONFIGDIR=/path/to/writable/.mplconfig`）。

既存の PDF をページ単位で RGB PNG に落とす場合は `python src/scripts/export_paper_pdfs_to_rgb_png.py`（要 PyMuPDF。既定で複数の論文用 PDF を `archive/*_rgb.png` に出力）。

---

## 測定基準（MesurementCriteria）

```bash
python src/scripts/MesurementCriteria.py              # 既定: 全モデル一括（batch）
python src/scripts/MesurementCriteria.py gaussian   # Gaussian デモのみ
python src/scripts/MesurementCriteria.py real       # 実画像デモ（`AllLambda_PNG/2469.png`）のみ
python src/scripts/MesurementCriteria.py all          # gaussian → real → batch の順
```

| 項目 | 内容 |
|------|------|
| 出力先 | Gaussian デモの `mc_gaussian_skeletonization_effect.pdf` と `mc_gaussian_scale_range_multirange.pdf` はルート。一括・実画像デモの `mc_*.pdf` は `archive/` |
| 元ノートブック | [Notebooks/20260412_MesurementCriteria.ipynb](Notebooks/20260412_MesurementCriteria.ipynb) |
| 一括時の入力 | `Result/<カテゴリ>/<モデル>/LowImage/` と `SkeletonizeImage/` の PNG。無い組はスキップ |

---

## フラクタル次元の集計（FDMesure）

```bash
python src/scripts/FDMesure.py
```

- **出力 CSV 等の既定パスは `src/scripts/Result/`**（スクリプトの場所基準）。ルートの `Result/` とは別です。
- 特定モデルのみ: 環境変数 `TARGET_MODEL=RealSuture` など（スクリプト内の `MODEL_NAME_MAP` を参照）
- 元ノートブック: [Notebooks/FDMesure.ipynb](Notebooks/FDMesure.ipynb)

---

## リポジトリ構成

| パス | 内容 |
|------|------|
| `src/scripts/` | 実験・図版・測定用 Python スクリプト |
| `ScalingFractalTools/` | ボックスカウント用の同梱パッケージ |
| `pyproject.toml` | パッケージメタデータ（editable インストール用） |
| `requirements.txt` | pip 依存一覧と `-e .` |
| `Notebooks/` | Jupyter（探索・対話的な再現） |
| `RealSutureImages/` | 入力画像 |
| `AllLambda_PNG/` | 生成・中間 PNG |
| `Result/` | 実験出力・図表の一例（**Git 対象外**、`.gitignore`） |
| `Result/SutureFractal_PaperFigure/archive/` | 論文掲載外の図（`kp_*.png`、全モデル用 `mc_*.pdf`、sin 波の中間 PNG など） |
| `logs/` | 一部処理の `.log` / `.exit` |
| `tmp/` | 一時ファイル |

`Result` 配下の PNG を一覧する例: [Notebooks/ShowResultImages.ipynb](Notebooks/ShowResultImages.ipynb)

---

## `src/scripts` のスクリプト一覧

**一括オーケストレーション**

- `run_all_models.py` — 下記の複数スクリプトを順に実行

**カーネル設計**

- `KernelDesign_Step.py`
- `KernelDesign_Gausian.py`
- `KernelDesign_MexicanHat.py`

**パラメータ設計**

- `ParameterDesign_ABS.py`
- `ParameterDesign_Sin.py`
- `ParameterDesign_LowPass.py`

**二段階設計**

- `DualStageDesign_GivenPattern.py`
- `DualStageDesign_TimeDependentKernel.py`

**論文・測定・解析**

- `KernelAndParameterShape.py` — Figure 2/3 相当
- `MesurementCriteria.py` — スケルトン化・スケールレンジの PDF
- `paper_figure_pdf_color.py` — 論文用ラスタの実質グレー検出・`FIGURE_SCALAR_CMAP` による PDF 化（他スクリプトから利用）
- `export_png_to_pdf.py` — `archive/` の PNG をルートへ PDF 化（上記モジュール経由で疑似カラー対応）
- `export_gaussian_kernel_images_to_pdf.py` — Gaussian Low / Skeleton 代表 PNG を `SutureFractal_PaperFigure` へ PDF 化（同上）
- `export_paper_pdfs_to_rgb_png.py` — 論文用 PDF を `archive/` に RGB PNG でラスタライズ（PyMuPDF）
- `FDMesure.py` — フラクタル次元の CSV 集計

**Sin 波・ボックスカウント補助図**

- `sin_wave_builder.py` → `archive/u_sin_skeleton.png`
- `sin_wave_fractal.py` → `archive/sin_regression_ranges.png`（論文用 PDF は `export_png_to_pdf.py`）
- `plot_u_sin_skeleton_grid.py` → `archive/u_sin_skeleton_grid_dx_int_1p2_pow23.png`（論文用 PDF も `export_png_to_pdf.py`）

**その他**

- `ImageSave.py`, `PaperResult.py`, `PerModelFigure.py`
- `EquivalenceTest.py`
- `NewAllenCahn.py` — 関数定義中心（`run_all_models.py` からは既定で未呼び出し。必要なら `run_all_models.py` に追加）

---

## ノートブック（`Notebooks/`）

| ファイル | おおよその内容 |
|----------|------------------|
| `20260412_Figure2and3.ipynb` | Figure 2/3 の元 |
| `20260412_MesurementCriteria.ipynb` | 測定基準図の元 |
| `FDMesure.ipynb` | フラクタル次元集計の元 |
| `KernelDesign_*.ipynb`, `ParameterDesign_*.ipynb`, `DualStageDesign_*.ipynb` | 各モデル系 |
| `EquivalenceTest.ipynb`, `ImageSave.ipynb` | 検証・保存まわり |
| `ShowResultImages.ipynb`, `ShowImage.ipynb` | 結果・画像の確認用 |

カーネルにはこのプロジェクトの **`.venv`** を選ぶと依存が揃います。

---

## ログとトラブルシュート

- 一部の処理は `logs/` に `.log` と `.exit` を残します。失敗時は両方を確認してください。
- パスエラーが出る場合は、**カレントディレクトリがリポジトリルートか**、`FDMesure.py` のように **スクリプト基準の `Result/`** を参照していないかを確認してください。
