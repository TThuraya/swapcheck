"""Train every distinct (arch, train set, seed) the zoo needs. Model dir name: zoo_<arch>_<train>_s<seed>."""
import json, subprocess, sys
from pathlib import Path

z = json.load(open(Path(__file__).with_name("zoo.json")))
need = sorted({(c["arch"], c["train"], c["seed"]) for c in z["candidates"] + [z["reference"]]}, key=lambda t: ("b0", "b1", "b2").index(t[0]))
for arch, train, seed in need:
    name = f"zoo_{arch}_{train}_s{seed}"
    val = "corr_val" if train.startswith("corr") else "decor_val"
    subprocess.run([sys.executable, str(Path(__file__).with_name("train_lab_model.py")), "--name", name, "--arch", arch,
                    "--train", train, "--val", val, "--seed", str(seed), "--epochs", "6"], check=True)
print("ZOO_TRAINED")
