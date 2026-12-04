"""SwapCheck demo app: everything except the user interface (so it can be tested without a browser)."""
import json, os, shutil, subprocess, sys, time, uuid, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "app" / "runs"
RECIPES = {"none (as uploaded)": {}, "8-bit weights": {"w_bits": 8}, "4-bit weights": {"w_bits": 4, "w_group": 32},
           "prune 30 %": {"sparsity": 0.3}}
CONTEXT_NAMES = ("background", "floor", "structure", "wall", "road", "sky")


def unzip_to(src, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src) as z:
        z.extractall(dest)
    return dest


def find_model_dir(root):
    for cfg in sorted(Path(root).rglob("config.json")):
        if "__MACOSX" in cfg.parts:
            continue
        if (cfg.parent / "model.safetensors").exists() or (cfg.parent / "pytorch_model.bin").exists():
            return cfg.parent
    return None


def prepare_dataset(src, dest):
    raw = unzip_to(src, dest / "raw")
    dirs = [d for d in raw.rglob("*") if d.is_dir() and "__MACOSX" not in d.parts]
    imgs = next((d for d in dirs if d.name in ("images", "rgb")), None)
    labs = next((d for d in dirs if d.name in ("labels", "masks")), None)
    if imgs is None or labs is None:
        raise ValueError("the dataset zip needs an images/ (or rgb/) folder and a labels/ (or masks/) folder")
    split = dest / "data"
    (split / "rgb").mkdir(parents=True, exist_ok=True); (split / "masks").mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(imgs.glob("*.png")):
        if (labs / p.name).exists():
            shutil.copy(p, split / "rgb" / p.name); shutil.copy(labs / p.name, split / "masks" / p.name); n += 1
    if n == 0:
        raise ValueError("no image in images/ has a label PNG with the same name in labels/")
    return n


def class_names_from(model_dir):
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    return {int(k): v for k, v in cfg.get("id2label", {}).items()}


def prepare_run(ref_zip, cand_zips, data_zip, settings, log=print):
    """ref_zip, data_zip: paths or file-like objects; cand_zips: list of (name, file, recipe label).
    Returns the run directory, with config.json written."""
    run_dir = WORK / time.strftime("%Y%m%d-%H%M%S") / uuid.uuid4().hex[:6]
    log("Unpacking the reference model")
    ref_dir = find_model_dir(unzip_to(ref_zip, run_dir / "models" / "reference"))
    if ref_dir is None:
        raise ValueError("no config.json + model.safetensors found in the reference zip")
    cands = []
    for i, (name, f, recipe_label) in enumerate(cand_zips):
        log(f"Unpacking candidate {i + 1}: {name}")
        d = find_model_dir(unzip_to(f, run_dir / "models" / f"candidate_{i}"))
        if d is None:
            raise ValueError(f"no model found in {name}")
        rec = RECIPES[recipe_label]
        suffix = {"w_bits": f"_{rec.get('w_bits')}bit", "sparsity": "_pruned"}
        cid = Path(name).stem.replace(" ", "_").removeprefix("candidate_")[:40] + "".join(v for k, v in suffix.items() if rec.get(k))
        cands.append({"id": cid, "base": str(d), "description": d.name + ("" if not rec else f" + {recipe_label}"),
                      **({"recipe": rec} if rec else {})})
    log("Unpacking the validation images")
    n_found = prepare_dataset(data_zip, run_dir / "dataset")
    names = class_names_from(ref_dir)
    context = [k for k, v in names.items() if v.lower() in CONTEXT_NAMES]
    cfg = {"name": f"SwapCheck audit · {min(settings['n_images'], n_found)} of {n_found} images",
           "model_type": "lab", "num_classes": len(names),
           "dataset": {"type": "lab", "root": str(run_dir / "dataset"), "split": "data", "n": min(settings["n_images"], n_found)},
           "reference": {"id": "REFERENCE", "base": str(ref_dir), "description": ref_dir.name},
           "candidates": cands, "factors": [], "discover": {"K": int(settings["K"])},
           "skip_classes": [k for k in context if k != 0],
           "class_names": {str(k): v for k, v in names.items() if k != 0},
           "thresholds": {"acc_margin": float(settings["acc_margin"]), "dis_max": 1 - settings["agreement"] / 100,
                          "delta": float(settings["delta"]), "min_regions": int(settings["min_regions"]), "n_boot": 1000}}
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    targets = [v for k, v in names.items() if k not in context and k != 0]
    log(f"{len(cands)} candidate(s) · {cfg['dataset']['n']} images · object classes audited: {', '.join(targets)}")
    return run_dir


def run_audit(run_dir, on_line=print):
    """Runs the real SwapCheck audit in its own process (scikit-learn and PyTorch must not share one long-lived
    process because of an OpenMP clash). Streams its log lines. Returns the output directory."""
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "swapcheck_audit.py"), "--config",
                             str(run_dir / "config.json"), "--out", str(run_dir / "out")],
                            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        on_line(line.rstrip())
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("the audit process failed; see the log above")
    return run_dir / "out"


def previous_runs():
    """Run directories (each holding out/decision_record.json), newest first."""
    return sorted((p.parent.parent for p in WORK.glob("*/*/out/decision_record.json")), reverse=True)
