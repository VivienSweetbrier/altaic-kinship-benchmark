#!/usr/bin/env python3
"""
Single-command reproducibility runner for the Altaic & World Sprachbund Kinship Benchmark.

Usage:
    python run_all.py --verify-only      # Run fast integrity & invariant tests (<5s, no downloads)
    python run_all.py --stage 4          # Run only the 96-language tightened symmetric benchmark
    python run_all.py --stage all        # Reproduce all 4 empirical stages end-to-end
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STAGES = {
    "1": ("Stage 1: 34-Language Eurasian Altaic & Mari Calibration", ROOT / "scripts" / "run_altaic_kinship.py"),
    "2": ("Stage 2: 84-Language Seven-Sprachbund Global Benchmark", ROOT / "scripts" / "run_sprachbund_benchmark.py"),
    "3": ("Stage 3: Reviewer Upgrades (DFB-CV, PMI-LexStat, 34-Lang NeighborNet)", ROOT / "scripts" / "run_reviewer_upgrades.py"),
    "4": ("Stage 4: Tightened 96-Language Symmetric Benchmark & Ablations", ROOT / "scripts" / "run_tightened_benchmark.py"),
}


def run_script(label: str, script_path: Path) -> None:
    print(f"\n{'=' * 78}\n{label}\nScript: {script_path.relative_to(ROOT)}\n{'=' * 78}")
    t0 = time.time()
    res = subprocess.run([sys.executable, str(script_path)], cwd=str(ROOT))
    if res.returncode != 0:
        raise SystemExit(f"[ERROR] {label} failed with exit code {res.returncode}")
    print(f"[OK] {label} completed in {time.time() - t0:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Altaic vs. World Sprachbunds reproducibility pipeline.")
    parser.add_argument(
        "--stage",
        choices=["1", "2", "3", "4", "all"],
        default="all",
        help="Pipeline stage to execute (default: all).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only run tests/test_reproducibility.py against committed results and algorithmic invariants.",
    )
    args = parser.parse_args()

    if args.verify_only:
        run_script("Reproducibility & Integrity Verification Suite", ROOT / "tests" / "test_reproducibility.py")
        return

    keys = ["1", "2", "3", "4"] if args.stage == "all" else [args.stage]
    for k in keys:
        label, path = STAGES[k]
        run_script(label, path)

    run_script("Post-Run Reproducibility & Integrity Verification Suite", ROOT / "tests" / "test_reproducibility.py")


if __name__ == "__main__":
    main()
