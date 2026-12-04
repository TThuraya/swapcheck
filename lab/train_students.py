"""Train the phase 8 students (Counterfactual Distillation variants) listed in students.json."""
import json, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
S = json.load(open(ROOT / "phase_8_cf_distillation/preregistration/students.json"))
only = set(sys.argv[1:])
for s in S["students"]:
    if "base" in s or (only and s["id"] not in only):
        continue
    if s.get("concepts"):
        while not (ROOT / s["concepts"]).exists():
            time.sleep(30)
    cmd = [sys.executable, str(ROOT / "lab/train_cfd.py"), "--name", f"cfd_{s['id']}", "--arch", s["arch"], "--train", S["train"],
           "--val", S["val"], "--teacher", S["teacher"], "--edits", s["edits"], "--seed", str(s["seed"])]
    if s.get("concepts"):
        cmd += ["--concepts", str(ROOT / s["concepts"])]
    subprocess.run(cmd, check=True)
print("STUDENTS_TRAINED")
