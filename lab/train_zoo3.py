"""Train every model the phase 7 zoo needs (zoo3_<arch>_<train>_s<seed>), cheapest first."""
import json, re, subprocess, sys, time
from pathlib import Path
DATA = Path(__file__).resolve().parents[1] / "data" / "lab3"
z = json.load(open(Path(__file__).resolve().parents[1] / "phase_7_shortcut_finder/preregistration/zoo3.json"))
# data for corrA/B/C is generated last, so those models train last
bases = sorted({c["base"] for c in z["candidates"] + [z["reference"]]},
               key=lambda b: (any(t in b for t in ("corrA_", "corrB_", "corrC_")), b.split("_")[1], b))
for b in bases:
    arch, train, seed = re.match(r"zoo3_(b\d)_(.+)_s(\d+)$", b).groups()
    val = "corrABC_val" if train.startswith("corr") else "decor_val"
    while not (DATA / train / "DONE").exists() or not (DATA / val / "DONE").exists():
        time.sleep(30)
    subprocess.run([sys.executable, str(Path(__file__).with_name("train_lab_model.py")), "--name", b, "--arch", arch,
                    "--train", train, "--val", val, "--seed", seed, "--epochs", "6"], check=True)
print("ZOO3_TRAINED")
