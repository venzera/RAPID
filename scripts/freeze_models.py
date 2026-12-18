#!/usr/bin/env python3
"""Refit the three released models on the 427 PBEE S1 complexes.

Hyperparameters are chosen by the Stage 7 inner three-fold search. The grids
are the grids used in that stage. No new grid, feature, or split is introduced.
S2 affinities are not used for fitting or for choosing the hyperparameters.
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

for _key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_key] = "1"
os.environ.setdefault("PYTHONHASHSEED", "0")

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold

DEV = Path(__file__).resolve().parents[2]
S5 = DEV / "results" / "stage5" / "pbee_split"
S7 = DEV / "results" / "stage7"
OUT = Path(__file__).resolve().parents[1]
MODELS = OUT / "models"
BENCH = OUT / "benchmarks" / "pbee"

IC_ALL = ["IC_AA", "IC_AP", "IC_AC", "IC_PP", "IC_PC", "IC_CC"]
NIS = ["NIS_A", "NIS_C"]
S_ALL = ["S_AA", "S_AP", "S_AC", "S_PP", "S_PC", "S_CC"]
Q_ALL = ["Q_AA", "Q_AP", "Q_AC", "Q_PP", "Q_PC", "Q_CC"]
F_ATOMIC = [
    "f_opposite_charge", "f_like_charge", "f_donor_acceptor", "f_donor_donor",
    "f_acceptor_acceptor", "f_nonpolar_nonpolar", "f_aromatic_aromatic",
]
TOPOLOGY = ["H_normalized", "bin_H_normalized"]
PACKING = ["contact_density", "mean_voronoi_area", "area_per_residue", "voronoi_per_contact", "contact_area_cv"]
GRAPH = ["bin_n_nodes", "bin_mean_degree", "bin_var_degree", "bin_H_normalized", "bin_max_degree", "bin_graph_density"]
AROMATIC = ["n_aromatic_residue_pairs", "n_parallel_rings", "n_tshape_rings", "mean_ring_distance", "n_cation_pi"]
POLAR = ["n_interface_polar", "n_unsatisfied_polar", "unsatisfied_polar_fraction"]
GAP = ["mean_gap", "std_gap", "frac_gap_lt35"]
ET_GRID = [
    {"n_estimators": n, "max_depth": d, "min_samples_leaf": leaf}
    for n in (200, 400)
    for d in (8, None)
    for leaf in (5, 10)
]
CB_GRID = [
    {"depth": d, "learning_rate": lr, "iterations": 300, "l2_leaf_reg": 3.0}
    for d in (4, 6, 8)
    for lr in (0.05, 0.1)
]


def rmse(y, pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(y)) ** 2)))


def et_model(params):
    return ExtraTreesRegressor(random_state=42, n_jobs=1, **params)


def cb_model(params):
    return CatBoostRegressor(
        loss_function="RMSE",
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=1,
        **params,
    )


def inner_splits(n: int):
    splitter = KFold(n_splits=3, shuffle=True, random_state=42)
    return list(splitter.split(np.arange(n)))


def nested(x, y, grid, builder):
    splits = inner_splits(len(y))
    best, best_score = grid[0], np.inf
    for params in grid:
        scores = []
        for a, b in splits:
            model = builder(params)
            model.fit(x[a], y[a])
            scores.append(rmse(y[b], model.predict(x[b])))
        score = float(np.mean(scores))
        if score < best_score:
            best, best_score = params, score
    model = builder(best)
    model.fit(x, y)
    return model, best, best_score


def new_groups(columns: list[str]) -> dict[str, list[str]]:
    distance = [c for c in columns if c.startswith("n_") and any(tok in c for tok in ("_d0_3", "_d3_4", "_d4_5p5", "_d5p5_8"))]
    smooth = [c for c in columns if c.startswith("wexp_") or c.startswith("wgauss_")]
    return {
        "distance_bins": distance,
        "smooth_weights": smooth,
        "aromatic": AROMATIC,
        "polar_contact": POLAR,
        "gap_geometry": GAP,
    }


def metrics(y, pred) -> dict:
    y = np.asarray(y, float)
    pred = np.asarray(pred, float)
    err = pred - y
    return {
        "n": int(len(y)),
        "pearson_r": float(np.corrcoef(y, pred)[0, 1]),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
    }


def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    BENCH.mkdir(parents=True, exist_ok=True)
    feat = pd.read_csv(S5 / "features" / "features.csv")
    phys = pd.read_csv(S7 / "physical_features.csv")
    feat["pdb_id"] = feat["pdb_id"].astype(str)
    phys["pdb_id"] = phys["pdb_id"].astype(str)
    merged = feat.merge(phys, on="pdb_id", how="left")
    s1 = merged[merged.source_table == "S1"].reset_index(drop=True)
    s2 = merged[merged.source_table == "S2"].reset_index(drop=True)
    if len(s1) != 427 or len(s2) != 105:
        raise SystemExit(f"Expected 427 S1 and 105 S2 rows, found {len(s1)} and {len(s2)}")
    groups = new_groups(list(s1.columns))
    useful = ["distance_bins", "smooth_weights", "aromatic", "polar_contact", "gap_geometry"]
    for name in useful:
        missing = [c for c in groups[name] if c not in s1.columns]
        if missing:
            raise SystemExit(f"{name} missing {missing}")
    zero_fill = [c for name in useful for c in groups[name]]
    for frame in (s1, s2):
        for col in zero_fill:
            frame[col] = frame[col].fillna(0.0)
    f9 = [c for c in (IC_ALL + NIS + S_ALL + F_ATOMIC + TOPOLOGY + ["R_total"] + PACKING) if c in s1.columns]
    f4 = IC_ALL + ["N_total"] + GRAPH + NIS
    f_et = f9 + [c for name in useful for c in groups[name]]
    if len(f9) != 29 or len(f4) != 15 or len(f_et) != 120:
        raise SystemExit(f"Unexpected widths F9={len(f9)} F4={len(f4)} ET={len(f_et)}")
    y1 = s1.experimental_dG_kcal_mol.to_numpy(float)
    y2 = s2.experimental_dG_kcal_mol.to_numpy(float)
    saved = pd.read_csv(S7 / "s2_predictions.csv")
    specs = [
        ("rapid", "RAPID", "catboost", f9, "rapid.cbm", "best_predictive_catboost_F9", CB_GRID, cb_model),
        ("rapid-lite", "RAPID-Lite", "catboost", f4, "rapid_lite.cbm", "compact_catboost_F4", CB_GRID, cb_model),
        ("rapid-et", "RAPID-ET", "extratrees", f_et, "rapid_et.joblib", "best_predictive_extratrees_F9_plus_useful", ET_GRID, et_model),
    ]
    import catboost
    import sklearn

    meta_models = {}
    check_rows = []
    pred_frame = saved[["pdb_id", "y_true", "exact_prodigy_overlap"]].copy()
    for key, label, kind, cols, filename, saved_col, grid, builder in specs:
        t0 = time.perf_counter()
        print(f"Fitting {label} on {len(cols)} S1 features", flush=True)
        x1 = s1.loc[:, cols].to_numpy(float)
        x2 = s2.loc[:, cols].to_numpy(float)
        if not np.isfinite(x1).all() or not np.isfinite(x2).all():
            raise SystemExit(f"{label} feature matrix contains non-finite values")
        model, params, inner = nested(x1, y1, grid, builder)
        pred = np.asarray(model.predict(x2), float)
        elapsed = time.perf_counter() - t0
        path = MODELS / filename
        if kind == "catboost":
            model.save_model(str(path))
        else:
            import joblib

            joblib.dump(model, path)
        reference = saved[saved_col].to_numpy(float)
        delta = np.max(np.abs(pred - reference))
        print(f"  {label} inner RMSE {inner:.4f} max |ΔS2| {delta:.3e} in {elapsed:.1f}s params {params}", flush=True)
        pred_frame[key] = pred
        check_rows.append({"model": key, "max_abs_diff_vs_stage7_s2": delta, "fit_seconds": elapsed, **metrics(y2, pred)})
        safe_params = {k: ("null" if v is None else v) for k, v in params.items()}
        meta_models[key] = {
            "display_name": label,
            "algorithm": kind,
            "filename": filename,
            "format": "catboost" if kind == "catboost" else "joblib",
            "n_features": len(cols),
            "columns": cols,
            "zero_fill": [c for c in cols if c in zero_fill],
            "hyperparameters": safe_params,
            "fixed_hyperparameters": {
                "loss": "RMSE",
                "random_seed": 42,
                "thread_count": 1,
                "iterations": 300 if kind == "catboost" else None,
                "l2_leaf_reg": 3.0 if kind == "catboost" else None,
            },
            "inner_cv_rmse": inner,
            "selection": "Stage 7 three-fold inner search on S1 only; lowest mean RMSE, first grid point wins ties",
            "s2_max_abs_diff_vs_saved": delta,
        }
    pred_frame.to_csv(BENCH / "s2_refit_predictions.csv", index=False)
    pd.DataFrame(check_rows).to_csv(BENCH / "s2_refit_check.csv", index=False)
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "catboost": catboost.__version__,
        "platform": platform.platform(),
    }
    metadata = {
        "training_complexes": 427,
        "training_split": "PBEE S1",
        "excluded_from_training": "PBEE S2 affinities were not used for fitting, hyperparameter choice, or calibration",
        "production_default": "rapid",
        "production_default_reason": "CatBoost F9 had the higher Pearson correlation on the previously examined PBEE S2 benchmark (0.632) compared with RAPID-ET (0.581), which won S1 cross-validation (0.595).",
        "seed": 42,
        "inner_splits": 3,
        "outer_cv": "Stage 5 shuffled 10-fold splits; pooled out-of-fold metrics are the published S1 numbers and were not recomputed",
        "versions": versions,
        "models": meta_models,
    }
    (MODELS / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print("Wrote", MODELS / "metadata.json", flush=True)


if __name__ == "__main__":
    main()
