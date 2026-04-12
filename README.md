# SutureModel

縫合画像の数値実験・フラクタル解析と、論文用の図表をまとめたリポジトリです。

## セットアップ

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`ScalingFractalTools` は `requirements.txt` からインストールされます。

## よく使うコマンド

| 目的 | コマンド |
|------|----------|
| モデル一括実行 | `python src/scripts/run_all_models.py` |
| 論文 Figure 2/3（カーネル・パラメータ場） | `python src/scripts/KernelAndParameterShape.py` |
| 測定基準図（スケルトン化・スケールレンジ） | `python src/scripts/MesurementCriteria.py`（既定は全モデル一括） |

### Figure 2 / 3

```bash
python src/scripts/KernelAndParameterShape.py
```

- 出力: `Result/SutureFractal_PaperFigure/`（接頭辞 `kp_`）
- 元ノートブック: [Notebooks/20260412_Figure2and3.ipynb](Notebooks/20260412_Figure2and3.ipynb)
- 補助 PNG 用の任意入力: `Result/DualStageDesign/.../Sin_List.npy`、`Result/KernelDesign/Gaussian_Kernel/Kernel_result_Gaussian.npy`（無い場合は該当出力をスキップ）

### 測定基準（MesurementCriteria）

```bash
python src/scripts/MesurementCriteria.py              # 全モデル一括（batch）
python src/scripts/MesurementCriteria.py gaussian      # Gaussian カーネルデモのみ
python src/scripts/MesurementCriteria.py real         # 実縫合画像（AllLambda_PNG/2469.png）デモのみ
python src/scripts/MesurementCriteria.py all          # gaussian → real → batch の順
```

- 出力: `Result/SutureFractal_PaperFigure/`（接頭辞 `mc_`）。各モデルごとの PDF のみ（全モデル結合 PDF は出力しません）
- 元ノートブック: [Notebooks/20260412_MesurementCriteria.ipynb](Notebooks/20260412_MesurementCriteria.ipynb)
- 一括処理は `Result/<カテゴリ>/<モデル>/LowImage/` と `SkeletonizeImage/` の PNG を参照します。無い組はスキップされます。

## ディレクトリ

| パス | 内容 |
|------|------|
| `src/scripts/` | 実験・図版・測定プロット用スクリプト |
| `Notebooks/` | Jupyter（探索・対話的な再現） |
| `RealSutureImages/` | 入力画像 |
| `AllLambda_PNG/` | 生成・中間 PNG |
| `Result/` | 実験出力・図表（**Git 対象外**、`.gitignore`） |
| `logs/` | `.log` / `.exit` |
| `tmp/` | 一時ファイル |

生成した `Result` 内の PNG を一覧する例: [Notebooks/ShowResultImages.ipynb](Notebooks/ShowResultImages.ipynb)

## `src/scripts` の一覧（代表）

**パイプライン**

- `run_all_models.py`
- `DualStageDesign_GivenPattern.py`, `DualStageDesign_TimeDependentKernel.py`
- `KernelDesign_Step.py`, `KernelDesign_Gausian.py`, `KernelDesign_MexicanHat.py`
- `ParameterDesign_ABS.py`, `ParameterDesign_Sin.py`, `ParameterDesign_LowPass.py`
- `NewAllenCahn.py`, `EquivalenceTest.py`, `FDMesure.py`

**論文・測定用**

- `KernelAndParameterShape.py` — Figure 2/3 相当の PNG/PDF
- `MesurementCriteria.py` — スケルトン化・スケールレンジの PDF

**その他**

- `ImageSave.py`, `PaperResult.py`, `PerModelFigure.py` など

## ログ

一部の処理は `logs/` に `.log` と `.exit` を残します。失敗時は両方を確認してください。
