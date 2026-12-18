#!/usr/bin/env python3
"""Time RAPID and RAPID-Lite on the five PBEE representative complexes.

PBEE wall times are read from the completed timing experiment. This script
does not start PBEE. PDB download and mutant generation are outside the clock.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from rapid.inference import predict  # noqa: E402

SELECTED = DEV / "results" / "runtime_benchmark" / "selected_complexes.csv"
PBEE = DEV / "results" / "runtime_benchmark" / "pbee_timings.csv"
OUT = ROOT / "benchmarks" / "runtime"
REPEATS = 10


def sysctl(name: str) -> str:
    return subprocess.check_output(["sysctl", "-n", name], text=True).strip()


def cold_start(pdb: str, p1: str, p2: str, model: str, complex_id: str) -> float:
    code = (
        "import os\n"
        "for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):\n"
        "    os.environ[k]='1'\n"
        "from rapid.inference import predict\n"
        f"predict({pdb!r}, {p1!r}, {p2!r}, model={model!r}, complex_id={complex_id!r})\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, check=False, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise SystemExit(proc.stderr[-2000:])
    return elapsed


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    selected = pd.read_csv(SELECTED)
    selected = selected[selected.selected == True].copy()  # noqa: E712
    pbee = pd.read_csv(PBEE)
    rows = []
    repeats = []
    for rec in selected.itertuples(index=False):
        pdb = str((DEV / rec.prepared_pdb).resolve())
        pbee_runs = pbee[pbee.pdb_id == rec.pdb_id]
        pbee_wall = pbee_runs.parent_wall_s.to_numpy(float)
        for model in ("rapid", "rapid-lite"):
            print(f"Timing {model} {rec.pdb_id}", flush=True)
            warm = predict(pdb, rec.partner1, rec.partner2, model=model, complex_id=rec.pdb_id)
            if not str(warm["status"]).startswith("ok"):
                raise SystemExit(warm["error"])
            samples = []
            for i in range(REPEATS):
                row = predict(pdb, rec.partner1, rec.partner2, model=model, complex_id=rec.pdb_id)
                samples.append(row)
                repeats.append({
                    "model": row["model"],
                    "pdb_id": rec.pdb_id,
                    "repeat": i + 1,
                    "feature_seconds": row["feature_seconds"],
                    "inference_seconds": row["inference_seconds"],
                    "total_seconds": row["total_seconds"],
                    "voronoi_executed": row["voronoi_executed"],
                })
            feat = np.array([s["feature_seconds"] for s in samples])
            inf = np.array([s["inference_seconds"] for s in samples])
            total = np.array([s["total_seconds"] for s in samples])
            cold = cold_start(pdb, str(rec.partner1), str(rec.partner2), model, rec.pdb_id)
            med_total = float(np.median(total))
            med_pbee = float(np.median(pbee_wall))
            rows.append({
                "pdb_id": rec.pdb_id,
                "model": samples[0]["model"],
                "partner1": rec.partner1,
                "partner2": rec.partner2,
                "n_residues": int(rec.n_res_total),
                "n_heavy_atoms": int(rec.n_heavy_atoms),
                "n_interface_residues": int(rec.n_interface_residues),
                "n_warm_repeats": REPEATS,
                "feature_seconds_median": float(np.median(feat)),
                "feature_seconds_std": float(np.std(feat, ddof=1)),
                "inference_seconds_median": float(np.median(inf)),
                "inference_seconds_std": float(np.std(inf, ddof=1)),
                "total_seconds_median": med_total,
                "total_seconds_std": float(np.std(total, ddof=1)),
                "total_seconds_min": float(total.min()),
                "total_seconds_max": float(total.max()),
                "cold_start_seconds": cold,
                "pbee_wall_median_s": med_pbee,
                "pbee_wall_std_s": float(np.std(pbee_wall, ddof=1)),
                "pbee_replicate_1_s": float(pbee_runs.loc[pbee_runs.replicate == 1, "parent_wall_s"].iloc[0]),
                "speedup_vs_pbee_median_wall": med_pbee / med_total,
                "threads": 1,
                "timing_boundary": "warm median excludes interpreter startup; PBEE median is a fresh command including minimization",
            })
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "runtime_summary.csv", index=False)
    pd.DataFrame(repeats).to_csv(OUT / "runtime_repeats.csv", index=False)
    pbee.to_csv(OUT / "pbee_timings_source.csv", index=False)
    mem = int(sysctl("hw.memsize"))
    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": sysctl("machdep.cpu.brand_string"),
        "os_version": platform.mac_ver()[0],
        "machine": platform.machine(),
        "logical_cpus": int(sysctl("hw.ncpu")),
        "physical_cpus": int(sysctl("hw.physicalcpu")),
        "memory_gb": round(mem / (1024 ** 3), 2),
        "threads": 1,
        "warm_repeats": REPEATS,
        "warmup_discarded": 1,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    import biotite
    import catboost
    import sklearn

    versions.update({
        "biotite": biotite.__version__,
        "catboost": catboost.__version__,
        "scikit-learn": sklearn.__version__,
        "voronotalt": "1.1.479",
        "freesasa": "2.2.1",
        "biopython": "1.85",
        "prodigy_prot": "2.5.1",
    })
    note = (
        "PBEE times are the completed one-thread runs in results/runtime_benchmark/pbee_timings.csv. "
        "parent_wall_s is the fresh-command wall clock and includes interpreter startup, PyRosetta initialization, "
        "structure preparation, side-chain and all-atom minimization, Rosetta descriptors, and super-learner inference. "
        "Replicates 2 and 3 of 2AK4 ran at the same time; their walls are slower than the uncontended first replicate. "
        "The median uses all three replicates. RAPID warm times are ten in-process repeats after one discarded warmup, "
        "on the prepared PDB already on disk. Cold-start is one fresh Python process and is not the speedup denominator. "
        "RAPID-Lite does not build a Voronoi tessellation. No PBEE process was started by this script."
    )
    (OUT / "hardware.json").write_text(json.dumps({"hardware_software": versions, "note": note}, indent=2))
    print(summary[["pdb_id", "model", "total_seconds_median", "pbee_wall_median_s", "speedup_vs_pbee_median_wall"]].to_string(index=False))


if __name__ == "__main__":
    main()
