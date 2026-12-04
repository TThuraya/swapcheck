# SwapCheck simulator datasets

All datasets were generated for this project in the **Webots** robot simulator (scene and generator in `lab/webots/`
and in [webots-warehouse-amr-dataset](https://github.com/TThuraya/webots-warehouse-amr-dataset)). They are too large
for GitHub and are stored on Google Drive:

**Google Drive folder: https://drive.google.com/drive/folders/1O11xZvPCe__5b8jrFiO1bu2nQIfTzi1v?usp=sharing**

| Zip on Drive | Size | Used in the report for |
|---|---|---|
| `swapcheck_sim_lab2.zip` | 0.8 GB | Single-cue benchmark: faithfulness (RQ2) and shortcut detection (RQ1), 12 candidates M01–M12 |
| `swapcheck_sim_lab3.zip` | 1.7 GB | Multi-cue benchmark: concept discovery (RQ3), repair over five seeds (RQ4), end-to-end audits, worked example |
| `swapcheck_sim_lab4.zip` | 0.7 GB | Textured-cue study, faint worn hatch (strength 24), held-out lighting |
| `swapcheck_sim_lab4_L39.zip` | 0.5 GB | Textured-cue ladder, hatch strength 39 (same scene seeds as lab4) |
| `swapcheck_sim_lab4_L54.zip` | 0.5 GB | Textured-cue ladder, hatch strength 54 (same scene seeds as lab4) |
| `swapcheck_sim_lab4_calibration.zip` | 0.05 GB | Hatch-strength calibration renders (k0–k6) used to choose the ladder levels |

## What is in each split

Every split folder holds `rgb/` (320×240 robot-camera images), `masks/` (per-pixel class IDs, same file names) and
`metadata.jsonl` (one line per frame: random seed, robot pose, planned object and cue positions, render variant).

Classes: 0 background, 1 floor, 2 structure, 3 goods, 4 cart, 5 person, 6 forklift. Planted cues are labelled as
context (floor or structure), never as the object they predict.

| Split | Meaning |
|---|---|
| `*corr*_train`, `*corr*_val` | **Correlated**: each cue is placed in a fixed relation to its target (what a team collects at one site) |
| `*decor*_train`, `*decor*_val` | **Decorrelated**: the same cues placed at random, so they predict nothing |
| `design_cf`, `test_cf`, `stest_cf` | **Exact counterfactuals**: every scene rendered several times at the identical robot pose, once as generated and once with each object or cue physically removed (file suffixes `_full`, `_no_cart`, `_no_A`, …) |

| Dataset | Cues | Images (train / val / counterfactual renders) |
|---|---|---|
| lab2 | magenta marking under the cart; yellow marking never planted (control) | 2 × 3,000 / 2 × 400 / 600 design + 2,400 test (600 scenes × 4 renders) |
| lab3 | A magenta marking → cart; B cyan panel → worker; C lime bollard → forklift | 5 × 3,000 / 2 × 400 / 1,050 design + 5,600 test (800 scenes × 7 renders) |
| lab4 | worn ochre floor hatch under the cart, held-out dim warm lighting | 2 × 3,000 / 2 × 400 / 1,800 (600 scenes × 3 renders) |
| lab4_L39, lab4_L54 | the same hatch at strength 39 and 54 | 3,000 / 2 × 400 / 1,800 each |

Exactness checks: the robot pose is identical across renders of a scene (800 / 800 in lab3), and outside a removed
object only its shadow changes.

To use a zip, unzip it into `data/` of this repository (for example `data/lab3/corrABC_train/rgb/…`). The training
and audit scripts read `LAB_DATA` (e.g. `LAB_DATA=lab3`) to pick the dataset.
