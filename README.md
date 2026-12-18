# RAPID

RAPID predicts the binding free energy of a protein–protein complex from a coordinate file. The default model is a CatBoost regressor trained on 427 PBEE S1 complexes. It reads heavy-atom geometry only. It does not relax the structure and it does not call Rosetta, FoldX, or a protein language model.

Three models are included:

| Model | Key | Algorithm | Descriptors | S1 CV Pearson | S1 CV RMSE | S2 Pearson | S2 RMSE |
|---|---|---|---:|---:|---:|---:|---:|
| RAPID | `rapid` | CatBoost | 29, including Voronoi areas | 0.551 | 2.26 | 0.632 | 2.03 |
| RAPID-Lite | `rapid-lite` | CatBoost | 15, no Voronoi tessellation | 0.541 | 2.28 | 0.619 | 2.08 |
| RAPID-ET | `rapid-et` | Extra trees | 120, RAPID plus distance groups | 0.595 | 2.19 | 0.581 | 2.15 |

S1 values are pooled out-of-fold predictions. S2 values are the published PBEE validation set of 105 complexes, scored after the models were fit on S1 only. S2 was inspected during development, so it is not an untouched external test. RAPID is the default because it had the higher S2 correlation. RAPID-ET had the higher S1 correlation. Units are kcal/mol. RMSE is in kcal/mol.

On this S2 set the published PBEE super learner is Pearson 0.68 and RMSE 1.98 kcal/mol in Figure 3 of Chaves et al., *J. Chem. Inf. Model.* 2025 (the article text also quotes 0.70). RAPID is the faster model on the complexes timed here. The comparison table is in `paper/tables/`.

## Installation

The descriptor code needs Python 3.10 or newer, CatBoost, scikit-learn, Biotite, Biopython, FreeSASA, and PRODIGY. RAPID and RAPID-ET also need Voronota-LT (`voronotalt`). RAPID-Lite does not import it.

```bash
conda env create -f environment.yml
conda activate rapid
pip install -e .
```

The models in `models/` are loaded from the repository tree or from the directory in `RAPID_MODELS`. They were fit on S1 with the Stage 7 hyperparameters. They are not retrained at scoring time.

## Command line

```bash
rapid score \
    --pdb complex.pdb \
    --partner1 A \
    --partner2 B \
    --model rapid
```

Multi-chain partners use commas. A string without a comma is read one character at a time, which matches the PBEE tables (`ABD` is chains A, B, and D).

```bash
rapid score \
    --pdb complex.pdb \
    --partner1 A,B \
    --partner2 C \
    --model rapid-lite
```

Batch scoring reads a CSV with a structure path and two partner columns. Recognized path names are `pdb`, `path`, `structure`, `prepared_path`, and `pdb_path`.

```bash
rapid batch \
    --manifest complexes.csv \
    --output predictions.csv \
    --model rapid
```

Each row reports the complex id, the partner chains, predicted ΔG in kcal/mol, the model name, feature-extraction time, inference time, total time, and a status. A missing chain, a partner with no standard heavy atoms, or an empty interface is returned as an error and does not produce a number. Nonstandard residues are omitted and listed in the status. Missing backbone atoms are reported; the atoms that are present are still used, which is how the training structures were read.

## Python

```python
from rapid import predict

result = predict("complex.pdb", partner1="A", partner2="B", model="rapid")
print(result["delta_g_kcal_mol"], result["status"])
```

`model` is `rapid`, `rapid-lite`, or `rapid-et`.

## What the descriptors are

Residue contacts are heavy-atom pairs within 5.5 Å. NIS percentages come from FreeSASA through the PRODIGY routine. RAPID adds intermolecular Voronoi areas from Voronota-LT (probe 1.4 Å), atomic-area fractions, an area-weighted contact graph, and packing ratios of those counts and areas. RAPID-Lite keeps the contact counts, the unweighted contact graph, and NIS. RAPID-ET adds distance-binned atomic counts, smooth distance weights, aromatic geometry, a polar-contact count, and the mean and spread of short intermolecular distances. Those additions are geometric counts. They are not energies, and FoldX or Rosetta terms are not inputs.

The mathematical definitions are in `paper/Methods.md`.

## Benchmarks

`benchmarks/pbee/S1.csv` and `S2.csv` list the complexes, partners, and experimental affinities. `benchmarks/pbee/results.csv` holds the S2 predictions of the frozen models. `scripts/reproduce_benchmark.py` scores the prepared S2 structures with the installed package and compares them with that file. Agreement is within 10^{-15} kcal/mol except PDB 1TO1, where the released unrounded tessellation keeps one near-zero contact that the archived rounded node count had dropped. RAPID changes by 0.011 kcal/mol on that complex.

`scripts/fetch_pdbs.py` downloads structures from RCSB and writes partner-chain PDB files. Those coordinate files are not part of the git repository.

The MDM2–p53 mutation example is in `benchmarks/mdm2_p53/`. FoldX BuildModel, which is not redistributed, builds one mutant at a time from `1YCR_Repair.pdb`. The script does not run RepairPDB. Generated mutant coordinates stay in `mutants/` and are gitignored.

```bash
export FOLDX_BIN=/path/to/foldx
export FOLDX_ROTABASE=/path/to/rotabase.txt
python scripts/generate_mutants.py
python scripts/score_mutations.py
```

This is a transfer test of an absolute-affinity model. The models were not trained on mutation ΔΔG. 1YCR is absent from S1 and S2. On the 26 quantitative mutations, RAPID has Pearson r = −0.415 and RAPID-Lite has r = 0.086. None of the seven censored predictions reach the experimental lower bound of 2 kcal/mol. Published DDMut-PPI Table S4 numbers are stored separately and were not recomputed.

Runtime numbers for five representative S2 complexes are in `benchmarks/runtime/`. PBEE times come from the completed one-thread experiment. This repository does not launch PBEE.

## Figures

```bash
python scripts/generate_figures.py
```

This writes Figure 1–4 as SVG, PDF, PNG, and HTML under `paper/figures/`, plus `paper/technical_report.html` and `paper/technical_report.pdf`. Source columns are in `paper/figure_data/`.

## Limitations

The models predict absolute ΔG for a bound complex. They were not trained to predict ΔΔG, and the MDM2–p53 numbers are a small demonstration. S2 was used when choosing RAPID as the default, so a complex set that was not part of Stages 4–7 is still required for an independent test. Performance depends on the experimental affinity source and on the partner-chain assignment. Incomplete crystal structures are scored from the atoms present. The PBEE super learner remains the higher-correlation published model on S2 and is much slower on the timed complexes because it minimizes the structure and refits its base learners.

## Reproducing the fit

`scripts/freeze_models.py` repeats the Stage 7 inner search on the saved S1 feature matrix and writes `models/`. It expects the development feature tables and does not search a new grid. The committed weights are that fit. S2 labels are not used.
