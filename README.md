# SwapCheck

Code and outputs for **SwapCheck**, a tool that checks whether a smaller (compressed) semantic segmentation model
can replace a larger reference model: before the swap, it tests whether the candidate relies on visual concepts
(shortcuts) more than the reference does, on the team's own images.

This repository holds the source code of the tool, the simulator and data generation, every experiment script,
and the outputs those scripts produced (results, figures, audit records and logs).

## What the tool does

1. **Behaviour screen.** Accuracy gap and pixel agreement against the reference.
2. **Concepts.** Named by a reviewer (a colour rule) or discovered by **ShortcutFinder**: SLIC superpixels around
   every object, described by colour, texture and surface class, clustered into 24 concepts.
3. **Differential attribution.** Each concept is erased (two fills: Telea inpainting and ring mean) and the drop in
   each model's confidence in the object is compared; a concept is flagged when the candidate's extra drop has a 95 %
   lower bound above δ = 0.03, against a negative control (the reference on a re-encoded copy of the image).
4. **Verdict.** SWAP, DON'T SWAP or NOT ENOUGH EVIDENCE, with a schema-validated JSON decision record and a one-page
   report per candidate.
5. **Repair.** Counterfactual distillation (`lab/train_cfd.py`) trains the small model to react to the erased
   concept the way the reference does; the warm repair starts from the existing small model.

## Repository layout

```
swapcheck/        the library: models and compression recipes, edits and fills, reliance measures, ShortcutFinder
                  (finder.py), audit (audit.py), report pages (report.py), decision-record schema
lab/              data production and training: Webots worlds, PROTOs and capture controllers (webots/), scene
                  configs, model training (train_lab_model.py, train_zoo*.py, train_students.py), counterfactual
                  distillation (train_cfd.py), evaluation and exact-counterfactual truth (lab_eval.py, lab3_truth.py)
scripts/          every experiment, analysis, figure and audit entry point (named by phase)
configs/          audit configurations
app/              the SwapCheck app (Streamlit) used for the demo
registry/         model, dataset and environment registries read by the code
phase_N_<name>/   per experiment phase:
  preregistration/  thresholds, model lists and frozen hashes written before each confirmatory test
  results/          CSV and JSON outputs, audit decision records and report PDFs
  figures/          figures, with FIGURE_INDEX.csv (script, commit and data hash behind each figure)
  visual_evidence/  contact sheets and example images
  matlab/           (phase 10) MATLAB braking, vibration and DOE models
```

| Phase | Experiment | Main scripts |
|---|---|---|
| 1 | Editing operators and fills on ADE20K | `phase1_edit_qa.py`, `phase1_figures.py` |
| 2 | Do accuracy-matched compressed models use different evidence? | `run_eval.py`, `analyze_reliance.py`, `clean_disagreement.py`, `phase2_*.py` |
| 3 | Does attribution predict failure under synthetic weather? | `make_corruptions.py`, `run_shift.py`, `analyze_h3.py`, `phase3_*.py` |
| 4 | Single-cue simulator benchmark: faithfulness and verdict rules | `lab/train_zoo.py`, `phase4_truth.py`, `phase4_verdicts.py`, `phase4_*.py` |
| 5 | SwapCheck v1 audits (simulator and ADE20K) | `swapcheck_audit.py` with `configs/lab_audit.json`, `configs/ade_b5_audit.json` |
| 6 | Multi-cue simulator benchmark | `lab/webots` (lab_capture3), `phase6_lab_qa.py`, `phase6_gate.py` |
| 7 | ShortcutFinder against exact truth | `lab/train_zoo3.py`, `phase7_finder.py`, `phase7_score.py`, `phase7_figures.py` |
| 8 | Counterfactual distillation | `lab/train_students.py`, `lab/train_cfd.py`, `phase8_eval.py`, `phase8_figures.py` |
| 9 | SwapCheck v2 discovery audit | `swapcheck_audit.py` with `configs/lab3_discover_audit.json`, `phase9_finder_ade.py` |
| 10 | Mechanical extension (MATLAB) | `phase_10_mechanical/matlab/*.m`, `phase10_detection.py`, `phase10_integrate.py` |
| 11 | Five matched seeds, warm repair, textured-cue ladder | `phase11_*.py`, `phase11_queue_*.sh`, `configs/phase11_repair_audit.json` |

## Data

The simulator datasets are generated with the Webots scene in `lab/webots/` (see also
[webots-warehouse-amr-dataset](https://github.com/TThuraya/webots-warehouse-amr-dataset)). The rendered datasets
used in the experiments are on Google Drive:
**[SwapCheck simulator datasets](https://drive.google.com/drive/folders/1O11xZvPCe__5b8jrFiO1bu2nQIfTzi1v?usp=sharing)**.
`DATASETS.md` describes every zip, split and cue. Unzip them into `data/` (not committed), for example
`data/lab3/corrABC_train/rgb/…`. ADE20K SceneParsing goes in `data/raw/ADEChallengeData2016/`.

## Install

```bash
pip install -r requirements.txt
```

Tested with Python 3.12 on an Apple M1 Max (PyTorch with the Metal backend).

## Run an audit

```bash
PYTHONPATH=. LAB_DATA=lab3 python scripts/swapcheck_audit.py --config configs/lab3_discover_audit.json --out results/audit_lab3
```

A config names the reference, the candidates, the validation data, the named factors (or `"discover"` for
ShortcutFinder) and the thresholds. Output: `decision_record.json`, `swapcheck_report.pdf`, one PDF and PNG page per
candidate, and `evidence/`. Re-draw the pages without re-running the audit:

```bash
PYTHONPATH=. python scripts/swapcheck_report.py --out results/audit_lab3
```

## Run the app

```bash
python -m streamlit run app/swapcheck_app.py --server.maxUploadSize 1024
```

Upload a reference model and candidate models (Hugging Face SegFormer folders as .zip) and validation images with
label masks; the app runs the same audit and shows each verdict and report.

## Train and repair simulator models

```bash
PYTHONPATH=. LAB_DATA=lab3 python lab/train_lab_model.py --help
PYTHONPATH=. LAB_DATA=lab3 python lab/train_cfd.py --help          # counterfactual distillation and warm repair
```

## Licences

ADE20K SceneParsing (MIT, research use). SegFormer weights (NVIDIA Source Code License, non-commercial research
use). No third-party models or data are included in this repository.
