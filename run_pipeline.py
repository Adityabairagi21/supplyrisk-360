"""Run the complete SupplyRisk 360 pipeline: notebooks 01 -> 08, executed in place.

Usage (from the project root, with the virtual environment active):
    python run_pipeline.py            # everything (~25-30 min on a laptop; DataCo training dominates)
    python run_pipeline.py --from 4   # resume from notebook 04
    python run_pipeline.py --only 8   # a single notebook
    python run_pipeline.py --tests    # also run pytest at the end
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ["01_dataset_inspection", "02_preprocessing_eda", "03_temporal_analytics", "04_ml_training",
             "05_model_evaluation", "06_explainable_ai", "07_supplier_analysis", "08_powerbi_export"]
REQUIRED_DATA = [
    ROOT / "data/raw/global/global_supply_chain_risk_2026.csv",
    ROOT / "data/raw/dataco/DataCoSupplyChainDataset.csv",
    ROOT / "data/raw/casra/repo/Supplier_Disruption_LogTable_Coded.csv",
]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", type=int, default=1)
    ap.add_argument("--only", type=int)
    ap.add_argument("--tests", action="store_true")
    ap.add_argument("--timeout", type=int, default=3600, help="per-notebook timeout (s)")
    args = ap.parse_args()

    missing = [str(p.relative_to(ROOT)) for p in REQUIRED_DATA if not p.exists()]
    if missing:
        print("Missing raw data files (see README > Data acquisition):\n  " + "\n  ".join(missing))
        return 2

    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    subprocess.run([sys.executable, str(ROOT / "tools/build_notebooks.py")], check=True, env=env)
    todo = [NOTEBOOKS[args.only - 1]] if args.only else NOTEBOOKS[args.start - 1:]
    t_all = time.time()
    for nb in todo:
        t0 = time.time()
        print(f"\n>> {nb} ...", flush=True)
        r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                            "--inplace", f"--ExecutePreprocessor.timeout={args.timeout}",
                            str(ROOT / "notebooks" / f"{nb}.ipynb")], env=env, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stderr[-4000:])
            print(f"FAILED {nb} after {time.time() - t0:.0f}s")
            return 1
        print(f"OK {nb} ({time.time() - t0:.0f}s)", flush=True)
    if "08_powerbi_export" in todo:
        subprocess.run([sys.executable, str(ROOT / "tools/build_powerbi_package.py")], check=True, env=env)
        subprocess.run([sys.executable, str(ROOT / "tools/build_pbip.py")], check=True, env=env)
    print(f"\nPipeline finished in {(time.time() - t_all) / 60:.1f} min. Exports: powerbi/exports/")
    if args.tests:
        return subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, env=env).returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
