from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
STEPS = (
    HERE / "detection_update.py",
    HERE / "counting.py",
    HERE / "wavesfm_finetune" / "finetune.py",
    HERE / "machine_learning" / "classify.py",
    HERE / "deep_learning" / "run_benchmark.py",
    HERE / "deep_learning" / "run_unet.py",
)


def main():
    for step in STEPS:
        print(f"\n=== {step.relative_to(HERE)} ===", flush=True)
        subprocess.run([sys.executable, "-X", "utf8", "-B", str(step)], cwd=HERE, check=True)
    print("\nAll people-count evaluations refreshed.", flush=True)


if __name__ == "__main__":
    main()
