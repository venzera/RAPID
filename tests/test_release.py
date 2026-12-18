"""Checks that do not need the PBEE structure cache."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rapid.structure import parse_chains


def test_parse_chains_matches_pbee_tables():
    assert parse_chains("ABD") == ["A", "B", "D"]
    assert parse_chains("A,B") == ["A", "B"]
    assert parse_chains(["HL", "A"]) == ["HL", "A"]


def test_metadata_feature_counts():
    import json

    meta = json.loads((ROOT / "models" / "metadata.json").read_text())
    assert meta["models"]["rapid"]["n_features"] == 29
    assert meta["models"]["rapid-lite"]["n_features"] == 15
    assert meta["models"]["rapid-et"]["n_features"] == 120
    assert meta["models"]["rapid"]["hyperparameters"]["depth"] == 8
    assert meta["models"]["rapid-lite"]["hyperparameters"]["depth"] == 6
    assert meta["models"]["rapid-et"]["hyperparameters"]["n_estimators"] == 400
    assert "Q_AA" not in meta["models"]["rapid"]["columns"]
    assert "S_AA" not in meta["models"]["rapid-lite"]["columns"]


def test_rapid_lite_does_not_import_voronoi():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    env["OMP_NUM_THREADS"] = "1"
    pdb = ROOT / "benchmarks" / "mdm2_p53" / "1YCR_Repair.pdb"
    code = f"""
import sys
from rapid.features import extract
rec, _times = extract({str(pdb)!r}, 'A', 'B', 'rapid-lite')
assert rec['voronoi_executed'] is False
assert rec['N_total'] > 0
print('imported', 'voronotalt' in sys.modules)
print('dg_features', rec['NIS_A'] > 0)
"""
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, text=True, capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "imported False" in proc.stdout
