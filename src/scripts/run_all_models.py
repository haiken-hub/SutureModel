import subprocess
from pathlib import Path
import os
import sys


def run_script(script_name: str, env: dict | None = None) -> None:
    """指定したスクリプトを python3 で実行する。"""
    print("=" * 80)
    print(f"開始: {script_name}")
    print("=" * 80)
    try:
        subprocess.run(
            ["python3", script_name],
            check=True,
            env=env,
        )
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] {script_name} の実行中にエラーが発生しました (returncode={e.returncode})")


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    # 任意: --max-samples N でサンプル数を上限カット（環境変数 MAX_SAMPLES を各スクリプトへ渡す）
    max_samples = None
    if "--max-samples" in sys.argv:
        idx = sys.argv.index("--max-samples")
        if idx + 1 >= len(sys.argv):
            raise ValueError("`--max-samples` の後ろに整数を指定してください。例: --max-samples 20")
        max_samples = int(sys.argv[idx + 1])

    child_env = None
    if max_samples is not None and max_samples > 0:
        child_env = dict(os.environ)
        child_env["MAX_SAMPLES"] = str(max_samples)
    # このフォルダ内にある各モデル用スクリプト
    scripts = [
        "KernelDesign_Gausian.py",
        "KernelDesign_Step.py",
        "KernelDesign_MexicanHat.py",
        "ParameterDesign_ABS.py",
        "ParameterDesign_LowPass.py",
        "ParameterDesign_Sin.py",
        "DualStageDesign_GivenPattern.py",
        "DualStageDesign_TimeDependentKernel.py",
        "ImageSave.py",
        "PaperResult.py",
        "FDMesure.py",
        "PerModelFigure.py",
        "EquivalenceTest.py",
        # `NewAllenCahn.py` は関数定義のみの可能性があるため、必要ならここに追加
    ]

    for script in scripts:
        script_path = base_dir / script
        if not script_path.exists():
            print(f"[SKIP] {script} が見つかりません。")
            continue
        run_script(str(script_path), env=child_env)

    print("=" * 80)
    print("全てのモデルスクリプトの実行が完了しました。")
    print("=" * 80)


if __name__ == "__main__":
    main()

