"""Figure provenance: every saved figure gets a row in its phase's figures/FIGURE_INDEX.csv."""
import csv, hashlib, subprocess, datetime
from pathlib import Path


def git_commit():
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    return (r.stdout.strip() or "uncommitted") + ("+dirty" if dirty else "")


def data_hash(paths):
    h = hashlib.sha256()
    for p in sorted(map(str, paths)):
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:16]


def save_figure(fig, path, script, inputs, description, dpi=130):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    phase_dir = next(p for p in path.parents if p.name.startswith("phase_"))
    index = phase_dir / "figures" / "FIGURE_INDEX.csv"
    rows = list(csv.DictReader(open(index))) if index.exists() else []
    rows = [r for r in rows if r["figure"] != str(path)]
    rows.append({"figure": str(path), "script": script, "commit": git_commit(), "data_hash": data_hash(inputs),
                 "created": datetime.datetime.now().isoformat(timespec="seconds"), "description": description})
    with open(index, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
