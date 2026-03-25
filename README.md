# Paper Project

このリポジトリは、縫合画像関連の解析・実験スクリプトと、論文用の結果をまとめた作業ディレクトリです。

## ディレクトリ構成

- `src/scripts` : 実験・解析の Python スクリプト
- `Notebooks` : ノートブック
- `RealSutureImages` : 入力画像データ
- `AllLambda_PNG` : 生成画像・中間画像
- `Result` : 最終結果（図、PDF など）
- `logs` : 実行ログ（`.log`）と終了コード（`.exit`）
- `tmp` : キャッシュ・一時ファイル
- `.venv` : Python 仮想環境

## 全スクリプト一覧（`src/scripts`）

- `src/scripts/DualStage設計_GivenPattern.py`
- `src/scripts/DualStage設計_TimeDependentKernel.py`
- `src/scripts/EquivalenceTest.py`
- `src/scripts/FDMesure.py`
- `src/scripts/ImageSave.py`
- `src/scripts/Kernel設計_Gausian.py`
- `src/scripts/Kernel設計_MexicanHat.py`
- `src/scripts/Kernel設計_Step.py`
- `src/scripts/NewAllenCahn.py`
- `src/scripts/Parameter設計_ABS.py`
- `src/scripts/Parameter設計_LowPass.py`
- `src/scripts/Parameter設計_Sin.py`
- `src/scripts/PerModelFigure.py`
- `src/scripts/ShowImage.py`
- `src/scripts/run_all_models.py`

## セットアップ

1. 仮想環境を有効化
2. 依存関係をインストール

```bash
pip install -r requirements.txt
```

## 実行例

代表的な実行スクリプト:

```bash
python src/scripts/run_all_models.py
```

個別スクリプト例:

```bash
python src/scripts/FDMesure.py
python src/scripts/ShowImage.py
```

## ログ

- ログファイルは `logs` に出力・保存します。
- 実行結果の確認時は `.log` と `.exit` を併せて確認してください。

## 備考

- 一時ファイルやキャッシュは `tmp` 配下にまとめています。
- 論文成果物は `Result` 配下を参照してください。
