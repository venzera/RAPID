#!/usr/bin/env python3
"""Build one FoldX model per MDM2–p53 mutation.

RepairPDB is not run. Each mutation is introduced independently with
BuildModel, and the paired FoldX wild-type coordinate file is kept so that
local coordinate moves applied to both partners cancel in ΔΔG. Generated
coordinate files stay in benchmarks/mdm2_p53/mutants and are not part of the
release commit.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

import pandas as pd

AA = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY",
    "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN",
    "P": "PRO", "Q": "GLN", "R": "ARG", "S": "SER", "T": "THR", "V": "VAL",
    "W": "TRP", "Y": "TYR",
}
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PDB = ROOT / "benchmarks" / "mdm2_p53" / "1YCR_Repair.pdb"
DEFAULT_OUT = ROOT / "benchmarks" / "mdm2_p53" / "mutants"
MUTATIONS = ROOT / "benchmarks" / "mdm2_p53" / "mutations.csv"


def parse_mutation(code: str) -> tuple[str, str, int, str]:
    code = str(code).strip()
    if len(code) < 4 or not code[0].isalpha() or not code[1].isalpha() or not code[-1].isalpha():
        raise ValueError(f"Cannot parse FoldX mutation {code}")
    wt, chain, mutant = code[0], code[1], code[-1]
    residue = int(code[2:-1])
    return wt, chain, residue, mutant


def residue_names(pdb_path: Path) -> dict[tuple[str, int], set[str]]:
    found: dict[tuple[str, int], set[str]] = {}
    for line in pdb_path.read_text().splitlines():
        if not line.startswith("ATOM") or len(line) < 26:
            continue
        resname = line[17:20].strip()
        chain = line[21].strip()
        try:
            resseq = int(line[22:26])
        except ValueError:
            continue
        found.setdefault((chain, resseq), set()).add(resname)
    return found


def foldx_bin() -> str:
    return os.environ.get("FOLDX_BIN", "/Users/venzel/programs/foldx2026/foldxMac/foldx")


def rotabase() -> Path:
    env = os.environ.get("FOLDX_ROTABASE")
    if env:
        return Path(env)
    return Path("/Users/venzel/programs/foldx2026/foldxWindows/rotabase.txt")


def run_one(code: str, pdb_path: Path, out_root: Path) -> dict:
    work = out_root / code
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    shutil.copy(rotabase(), work / "rotabase.txt")
    local_pdb = work / pdb_path.name
    shutil.copy(pdb_path, local_pdb)
    (work / "individual_list.txt").write_text(f"{code};\n")
    command = [
        "arch", "-x86_64", foldx_bin(),
        "--command=BuildModel",
        f"--pdb={local_pdb.name}",
        "--mutant-file=individual_list.txt",
        "--numberOfRuns=1",
        "--out-pdb=1",
    ]
    log_path = work / "foldx.log"
    with log_path.open("w") as handle:
        proc = subprocess.run(command, cwd=work, stdout=handle, stderr=subprocess.STDOUT, check=False)
    mutant = work / f"{local_pdb.stem}_1.pdb"
    wild = work / f"WT_{local_pdb.stem}_1.pdb"
    return {
        "foldx_mutation": code,
        "returncode": proc.returncode,
        "mutant_pdb": str(mutant) if mutant.is_file() else "",
        "wildtype_pdb": str(wild) if wild.is_file() else "",
        "log": str(log_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdb", type=Path, default=DEFAULT_PDB)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    table = pd.read_csv(MUTATIONS)
    residues = residue_names(args.pdb)
    failures = []
    for code in table.foldx_mutation:
        wt, chain, resseq, _mut = parse_mutation(code)
        names = residues.get((chain, resseq), set())
        expected = AA[wt]
        if expected not in names:
            failures.append(f"{code}: expected {expected} at {chain}{resseq}, found {sorted(names) or 'no residue'}")
    if failures:
        raise SystemExit("Wild-type residue check failed:\n" + "\n".join(failures))
    print(f"Wild-type residues match {args.pdb.name} for {len(table)} mutations", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, code in enumerate(table.foldx_mutation, start=1):
        print(f"[{i}/{len(table)}] {code}", flush=True)
        rows.append(run_one(str(code), args.pdb, args.output))
    manifest = pd.DataFrame(rows)
    manifest.to_csv(args.output / "manifest.csv", index=False)
    bad = manifest[(manifest.returncode != 0) | (manifest.mutant_pdb == "") | (manifest.wildtype_pdb == "")]
    print(f"Generated {len(manifest) - len(bad)}/{len(manifest)} paired structures", flush=True)
    if len(bad):
        raise SystemExit(bad.to_string(index=False))


if __name__ == "__main__":
    main()
