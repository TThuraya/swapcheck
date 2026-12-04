"""SwapCheck report: one page per candidate plus a portfolio summary, drawn from a decision record.

Written for the person who owns the deployment (an engineer or manager, not an ML specialist): each chart says in
words what it shows, each number sits next to its limit, and the visual evidence comes from the team's own images.
Draws only from decision_record.json and the arrays in <out>/evidence; no model is run here, so a report can be
re-drawn at any time (scripts/swapcheck_report.py).
"""
import hashlib, json, textwrap
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Rectangle

INK, INK2, MUTED, LINE, SURFACE, PANEL = "#1f2433", "#596075", "#8a90a0", "#e3e1db", "#f7f6f2", "#ffffff"
STATUS = {"pass": ("#1a7f4b", "#e2f2e9"), "fail": ("#c0392b", "#fbe4df"), "na": ("#6b7280", "#eceef2")}
VERDICT = {"SWAP": STATUS["pass"], "DON'T SWAP": STATUS["fail"], "NOT ENOUGH EVIDENCE": STATUS["na"]}
OBJ, PAT, DIFF = "#2a6fdb", "#f28c28", np.array([227, 73, 72])
W, H = 8.27, 11.69
BASE = np.array([[205, 205, 205], [31, 119, 180], [255, 127, 14], [44, 160, 44], [214, 39, 40], [148, 103, 189],
                 [140, 86, 75], [227, 119, 194], [127, 127, 127], [188, 189, 34], [23, 190, 207]], np.uint8)


# ------------------------------------------------------------------ small drawing helpers
def _style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK, "axes.edgecolor": LINE,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def _box(fig, x, y, w, h, fc=PANEL, ec=LINE, lw=0.8, r=0.012):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", mutation_aspect=W / H,
                                      transform=fig.transFigure, fc=fc, ec=ec, lw=lw, zorder=-1))


def _rect(fig, x, y, w, h, fc, ec="none", lw=0):
    fig.patches.append(Rectangle((x, y), w, h, transform=fig.transFigure, fc=fc, ec=ec, lw=lw, zorder=-1))


def _wrap(s, width):
    return "\n".join(textwrap.wrap(s, width))


def _label(fig, x, y, text, color=INK2, size=7.2):
    fig.text(x, y, text.upper(), fontsize=size, fontweight="bold", color=color, va="top")


def _chip(fig, x, y, status, text, size=6.8, ha="left"):
    fg, bg = STATUS[status]
    fig.text(x, y, f" {text} ", fontsize=size, fontweight="bold", color=fg, ha=ha, va="center",
             bbox=dict(boxstyle="round,pad=0.25", fc=bg, ec=fg, lw=0.6))


def _palette(n):
    if n <= len(BASE):
        return BASE
    return np.concatenate([BASE, np.random.default_rng(3).integers(40, 230, (n - len(BASE), 3)).astype(np.uint8)])


def _colorize(lbl, n):
    pal = _palette(max(n, int(lbl[lbl != 255].max()) + 1 if (lbl != 255).any() else n))
    out = pal[np.where(lbl == 255, 0, lbl)]
    out[lbl == 255] = 250
    return out


def _thumb(fig, rect, img, title=None, outlines=()):
    ax = fig.add_axes(rect)
    ax.imshow(img, interpolation="bilinear")
    for mask, col, lw in outlines:
        if mask is not None and mask.any():
            ax.contour(mask.astype(float), levels=[0.5], colors=col, linewidths=lw)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(LINE)
    if title:
        ax.set_title(title, fontsize=6.6, color=INK2, pad=2.5)
    return ax


def _cname(record, cls):
    return {int(k): v for k, v in (record.get("class_names") or {}).items()}.get(int(cls), f"class {cls}")


def _plural(word):
    return {"person": "people", "goods": "goods"}.get(word, word if word.endswith("s") else word + "s")


def _short(p, record):
    """Chart label for a pattern: '#19 magenta, floor > cart' or a named factor."""
    target = _cname(record, p["cls"])
    if p.get("concept") is not None:
        colour = p["label"].split(" patches on the ")[0]
        where = _cname(record, p["piece_class"])
        return f"#{p['concept']} {colour} on {where}  >  {target}"
    return f"{p['label']}  >  {target}"


# ------------------------------------------------------------------ plain-language decision text
def _status(rec, record):
    th, s1 = record["thresholds"], rec["stage1"]
    mode = (record.get("search") or {}).get("mode", "named" if record["factors"] else "none")
    trig = rec["stage2"]["triggers"]
    nee = rec["verdict"] == "NOT ENOUGH EVIDENCE"
    return {"acc": "pass" if s1["miou_gap"] >= -th["acc_margin"] else "fail",
            "dis": "pass" if s1["disagreement"] <= th["dis_max"] else "fail",
            "short": "na" if mode == "none" or (nee and not trig) else "fail" if trig else "pass", "mode": mode}


def _pattern_phrase(p, record):
    if p.get("concept") is not None:
        return f"{p['label']} (pattern #{p['concept']})"
    return f"the {p['label']}"


def bottom_line(rec, record):
    th, s1, st = record["thresholds"], rec["stage1"], _status(rec, record)
    cid, best = rec["id"], record["recommendation"]["smallest_swap"]
    flagged = sorted([p for p in rec.get("patterns", []) if p["flagged"]], key=lambda p: -p["est"])
    gap, agree = s1["miou_gap"], 100 * (1 - s1["disagreement"])
    K = (record.get("search") or {}).get("K")
    if rec["verdict"] == "SWAP":
        tested = (f"none of the {K} patterns found in your images is relied on more than the reference does" if st["mode"] == "discover"
                  else "none of the named factors is relied on more than the reference does" if st["mode"] == "named"
                  else "no hidden-shortcut search was run, so shortcuts were not tested")
        body = (f"{cid} can replace the reference within the tested scope. It is within {abs(gap):.1f} accuracy points of the "
                f"reference, labels {agree:.1f}% of pixels the same way, and {tested}.")
        action = ("Recommended: this is the smallest candidate that passed every check." if best == cid else
                  f"Approved, but {best} is smaller and also passed every check." if best else "Approved.")
        return "Safe to swap", body, action
    if rec["verdict"] == "NOT ENOUGH EVIDENCE":
        body = f"SwapCheck could not reach a reliable verdict for {cid}: " + "; ".join(rec["reasons"]) + "."
        return "Not enough evidence", body, "Add validation images that contain the factor, then re-run the audit."
    parts = []
    if flagged:
        p = flagged[0]
        cls = _plural(_cname(record, p["cls"]))
        parts.append(f"{cid} recognises {cls} partly by {_pattern_phrase(p, record)}, which the reference ignores. When that "
                     f"pattern is erased, its confidence in {cls} drops {100 * p['est']:.0f} points more than the reference's, "
                     f"so at a site without it, it may miss {cls}.")
        if len(rec["stage2"]["triggers"]) > 1:
            parts.append(f"{len(rec['stage2']['triggers']) - 1} more pattern(s) were also flagged.")
    if st["acc"] == "fail":
        parts.append(f"{'It' if parts else cid} is {abs(gap):.2f} points less accurate than the reference (limit {th['acc_margin']:.1f}).")
    if st["dis"] == "fail":
        parts.append(f"{'It' if parts else cid} labels {100 * s1['disagreement']:.1f}% of pixels differently from the reference "
                     f"(limit {100 * th['dis_max']:.0f}%).")
    if not flagged and st["short"] == "pass":
        parts.append("No hidden shortcut was found: the problem is model capacity, not a shortcut.")
    alt = f" or choose {best}, which passed every check" if best else ""
    action = (f"Do not deploy. Retrain it with Counterfactual Distillation on the flagged pattern{alt}." if flagged else
              f"Do not deploy. Choose a larger candidate{(' such as ' + best) if best else ''}.")
    headline = "Hidden shortcut found" if flagged else "Too different from the reference"
    return headline, " ".join(parts), action


# ------------------------------------------------------------------ charts
def _bullet(fig, rect, value, lo, hi, limit, good_above, ref_at=None):
    ax = fig.add_axes(rect)
    ax.set_xlim(lo, hi); ax.set_ylim(0, 1)
    ok, bad = "#d6eedf", "#f6d8d1"
    ax.axvspan(lo, limit, color=bad if good_above else ok, lw=0)
    ax.axvspan(limit, hi, color=ok if good_above else bad, lw=0)
    ax.axvline(limit, color=INK, lw=1.1)
    if ref_at is not None:
        ax.axvline(ref_at, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    v = min(max(value, lo), hi)
    ax.barh(0.5, v - (ref_at if ref_at is not None else lo), left=ref_at if ref_at is not None else lo, height=0.42, color=INK)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=6.2, length=2, pad=1.5)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    return ax


def _patterns_chart(fig, rect, rec, record):
    pats = rec.get("patterns") or []
    ax = fig.add_axes(rect)
    if not pats:
        ax.axis("off")
        ax.text(0.5, 0.5, "no shortcut search was run" if _status(rec, record)["mode"] == "none" else "too few objects to test",
                ha="center", va="center", fontsize=8, color=MUTED, transform=ax.transAxes)
        return
    delta = 100 * record["thresholds"]["delta"]
    ys = np.arange(len(pats))[::-1]
    hi_x = max(max(100 * p["hi"] for p in pats), delta * 2.2) * 1.12
    lo_x = min(min(100 * p["lo"] for p in pats), 0) * 1.1 - 0.4
    for y, p in zip(ys, pats):
        col = STATUS["fail"][0] if p["flagged"] else "#9aa3b5"
        ax.barh(y, 100 * p["est"], height=0.56, color=col, alpha=0.95 if p["flagged"] else 0.75)
        ax.plot([100 * p["lo"], 100 * p["hi"]], [y, y], color=INK, lw=0.9, solid_capstyle="butt")
        ax.text(1.02, y, f"{100 * p['est']:+.1f}", fontsize=6.4, va="center", ha="left", transform=ax.get_yaxis_transform(),
                color=col if p["flagged"] else INK2, fontweight="bold" if p["flagged"] else "normal")
        if p.get("rgb"):
            ax.add_patch(Rectangle((-0.02 - 0.045, y - 0.28), 0.045, 0.56, transform=ax.get_yaxis_transform(),
                                   fc=np.array(p["rgb"]) / 255, ec=INK2, lw=0.4, clip_on=False))
    ax.axvline(delta, color=INK, lw=1, ls=(0, (3, 2)))
    ax.axvline(0, color=MUTED, lw=0.6)
    ax.text(delta, len(pats) - 0.35, " flag line", fontsize=6, color=INK, va="bottom")
    ax.set_xlim(lo_x, hi_x); ax.set_ylim(-0.6, len(pats) - 0.1)
    ax.set_yticks(ys, [_short(p, record) for p in pats], fontsize=6.4)
    ax.tick_params(axis="y", length=0, pad=16 if any(p.get("rgb") for p in pats) else 4)
    ax.tick_params(axis="x", labelsize=6.2, length=2, pad=1.5)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("extra confidence lost vs reference (points)", fontsize=6.4, labelpad=2)


def _dumbbell(fig, rect, ex, cls_name):
    ax = fig.add_axes(rect)
    rows = [("reference", ex["p_clean_ref"], ex["p_removed_ref"], "#6b7a99"), ("candidate", ex["p_clean"], ex["p_removed"], STATUS["fail"][0])]
    for y, (n, a, b, col) in zip([1, 0], rows):
        ax.annotate("", xy=(100 * b, y), xytext=(100 * a, y), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, shrinkA=3, shrinkB=1))
        ax.plot(100 * a, y, "o", ms=5, color=col)
        if abs(b - a) < 0.08:
            ax.text(100 * min(a, b) - 3, y, f"{100 * a:.0f}% → {100 * b:.0f}%", fontsize=6.6, ha="right", va="center", color=col, fontweight="bold")
            continue
        up = b >= a
        ax.text(100 * a + (-2.5 if up else 2.5), y, f"{100 * a:.0f}%", fontsize=6.4, ha="right" if up else "left", va="center", color=INK2)
        ax.text(100 * b + (2.5 if up else -2.5), y, f"{100 * b:.0f}%", fontsize=6.8, ha="left" if up else "right", va="center",
                color=col, fontweight="bold")
    ax.set_xlim(0, 100); ax.set_ylim(-0.6, 1.6)
    ax.set_yticks([1, 0], ["reference", "candidate"], fontsize=6.8)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=6, length=2, pad=1)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel(f"how sure each model is that this is a {cls_name} (%)", fontsize=6.4, labelpad=1.5)


# ------------------------------------------------------------------ the page
def candidate_page(pdf, rec, record, out_dir, record_hash):
    _style()
    out_dir = Path(out_dir)
    th, s1, st = record["thresholds"], rec["stage1"], _status(rec, record)
    search = record.get("search") or {}
    ev = rec.get("evidence") or {}
    arr = dict(np.load(out_dir / ev["file"])) if ev.get("file") and (out_dir / ev["file"]).exists() else {}
    fg, bg = VERDICT[rec["verdict"]]
    fig = plt.figure(figsize=(W, H))

    # header
    _rect(fig, 0, 0.925, 1, 0.075, INK)
    fig.text(0.05, 0.983, "SWAPCHECK  ·  MODEL SWAP AUDIT", fontsize=7.2, color="#aab2c5", fontweight="bold", va="top")
    fig.text(0.05, 0.955, f"Candidate {rec['id']}", fontsize=17, color="white", fontweight="bold", va="center")
    fig.text(0.05, 0.934, rec.get("description") or "", fontsize=8.2, color="#d5dae6", va="center")
    fig.text(0.95, 0.955, f"  {rec['verdict']}  ", fontsize=15, fontweight="bold", color="white", ha="right", va="center",
             bbox=dict(boxstyle="round,pad=0.42", fc=fg, ec="white", lw=1.2))
    ref = record["reference"]
    fig.text(0.05, 0.913, f"Audit: {record['audit']}   ·   Reference: {ref['id']} ({ref.get('description', '')})   ·   "
             f"{search.get('n_images', '?')} validation images   ·   {record['created'].replace('T', ' ')}", fontsize=6.6, color=INK2, va="top")

    # bottom line
    head, body, action = bottom_line(rec, record)
    if rec.get("mechanical"):
        mc = rec["mechanical"]
        body += f" Safe speed (braking model): {mc['v_safe_home']:.2f} m/s at home, {mc['v_safe_new']:.2f} m/s at a new site."
    _box(fig, 0.05, 0.805, 0.90, 0.093, fc=bg, ec=fg, lw=0.8)
    _rect(fig, 0.05, 0.805, 0.006, 0.093, fg)
    _label(fig, 0.07, 0.889, f"Bottom line  ·  {head}", color=fg, size=7.4)
    fig.text(0.07, 0.872, _wrap(body, 128 if rec.get("mechanical") else 118), fontsize=7.9 if rec.get("mechanical") else 8.3,
             va="top", linespacing=1.35)
    fig.text(0.07, 0.813, _wrap(action, 112), fontsize=8, fontweight="bold", va="bottom", color=INK, linespacing=1.3)

    # KPI tiles
    sv, rr, rs = rec["savings"], rec["savings_vs_reference"], ref["savings"]
    def _vs(r, less, more, ref_txt):
        return f"same as the reference ({ref_txt})" if abs(1 - r) < 0.005 else f"{abs(1 - r) * 100:.0f}% {less if r < 1 else more} than the reference ({ref_txt})"
    tiles = [("Model size", f"{sv['nominal_size_mb']:.1f} MB", _vs(rr["size_ratio"], "smaller", "larger", f"{rs['nominal_size_mb']:.0f} MB"), None),
             ("Computing per image", f"{sv['gmacs']:.1f} GMACs", _vs(rr["gmacs_ratio"], "less", "more", f"{rs['gmacs']:.1f}"), None),
             ("Accuracy vs reference", f"{s1['miou_gap']:+.2f} pts", f"limit -{th['acc_margin']:.1f}  ·  mIoU {s1['miou']:.1f} vs {ref['stage1']['miou']:.1f} ref", st["acc"]),
             ("Agreement with reference", f"{100 * (1 - s1['disagreement']):.1f}%", f"same label  ·  need at least {100 * (1 - th['dis_max']):.0f}%", st["dis"])]
    mech = rec.get("mechanical")
    if mech:
        drop = mech["v_safe_new"] < 0.9 * mech["v_safe_home"]
        tiles[3] = ("Agreement with ref.",) + tiles[3][1:]
        tiles.append(("Safe speed (m/s)", f"{mech['v_safe_home']:.2f} / {mech['v_safe_new']:.2f}",
                      f"m/s home / new site  ·  P(collision) <= {100 * mech['P_target']:.0f}%", "fail" if drop else "pass"))
    nt = len(tiles); gap = 0.016 if nt == 4 else 0.012
    tw = (0.90 - (nt - 1) * gap) / nt
    for i, (t, v, sub, status) in enumerate(tiles):
        x = 0.05 + i * (tw + gap)
        _box(fig, x, 0.705, tw, 0.088)
        _label(fig, x + 0.010, 0.784, t, size=6.4 if nt == 4 else 5.8)
        fig.text(x + 0.010, 0.751 if nt == 4 else 0.758, v, fontsize=14.5 if nt == 4 else 12.5, fontweight="bold", va="center")
        fig.text(x + 0.010, 0.722 if nt == 4 else 0.716, _wrap(sub, 37 if nt == 4 else 32), fontsize=6.2 if nt == 4 else 5.6, color=INK2,
                 va="center", linespacing=1.2)
        if status:
            word = ("PASS" if status == "pass" else "FAIL") if i < 4 else ("HOLDS" if status == "pass" else "DROPS")
            if nt == 4:
                _chip(fig, x + tw - 0.010, 0.751, status, word, ha="right")
            else:
                _chip(fig, x + 0.010, 0.737, status, word, ha="left", size=5.8)

    # decision path
    _box(fig, 0.05, 0.585, 0.90, 0.108)
    _label(fig, 0.07, 0.684, "How the decision was made")
    fig.text(0.95 - 0.02, 0.684, "Every check runs on your own validation images. Any failed check means DON'T SWAP.",
             fontsize=6.5, color=INK2, va="top", ha="right")
    trig = rec["stage2"]["triggers"]
    c3 = {"discover": f"{len(trig)} of {search.get('K', '?')} patterns flagged",
          "named": f"{len(trig)} of {len(record['factors'])} named factors flagged", "none": "not run"}[st["mode"]]
    boxes = [("1  Accuracy", f"{s1['miou_gap']:+.2f} pts vs reference", st["acc"]),
             ("2  Agreement", f"{100 * (1 - s1['disagreement']):.1f}% pixels agree", st["dis"]),
             ("3  Shortcut search", c3, st["short"])]
    bw, bx = 0.19, [0.07, 0.29, 0.51]
    for (t, v, status), x in zip(boxes, bx):
        f2, b2 = STATUS[status]
        _box(fig, x, 0.608, bw, 0.056, fc=b2, ec=f2, lw=0.9)
        fig.text(x + 0.012, 0.652, t, fontsize=7.6, fontweight="bold", va="center")
        fig.text(x + 0.012, 0.633, v, fontsize=7, va="center", color=INK)
        fig.text(x + 0.012, 0.616, {"pass": "PASSED", "fail": "FAILED", "na": "NOT RUN" if st["mode"] == "none" else "INCONCLUSIVE"}[status],
                 fontsize=6.4, fontweight="bold", color=f2, va="center")
    for x in (0.262, 0.482):
        fig.text(x + 0.004, 0.636, "+", fontsize=12, color=MUTED, ha="center", va="center", fontweight="bold")
    fig.text(0.722, 0.636, "→", fontsize=15, color=INK, ha="center", va="center")
    _box(fig, 0.75, 0.608, 0.18, 0.056, fc=fg, ec=fg)
    fig.text(0.84, 0.645, rec["verdict"], fontsize=10.5 if len(rec["verdict"]) < 12 else 8, fontweight="bold", color="white", ha="center", va="center")
    fig.text(0.84, 0.621, "verdict", fontsize=6.4, color="white", ha="center", va="center")
    sham = record["controls"]["sham_triggers"]
    fig.text(0.07, 0.596, ("Trust check passed: the reference compared with itself on re-saved images raised no false alarm."
                           if not sham else f"Trust check FAILED: the reference raised {len(sham)} false alarm(s) against itself; shortcut results are unreliable.")
             if st["mode"] != "none" else "Trust check not run (no shortcut search).", fontsize=6.4, color=INK2, va="center")

    # checks 1-2 panel
    _box(fig, 0.05, 0.305, 0.43, 0.268)
    _label(fig, 0.07, 0.563, "Checks 1-2  ·  Behaviour on your images")
    fig.text(0.07, 0.541, "Accuracy vs reference (points of mIoU)", fontsize=7.2, fontweight="bold", va="center")
    fig.text(0.46, 0.541, f"{s1['miou_gap']:+.2f}", fontsize=7.6, fontweight="bold", ha="right", va="center", color=STATUS[st["acc"]][0])
    m = th["acc_margin"]
    _bullet(fig, [0.07, 0.512, 0.39, 0.017], s1["miou_gap"], min(-2.5 * m, s1["miou_gap"] * 1.15), 1.0, -m, True, ref_at=0)
    fig.text(0.07, 0.494, f"green = within the allowed {m:.1f}-point drop; dashed line = the reference", fontsize=6, color=MUTED, va="center")
    agree, need = 100 * (1 - s1["disagreement"]), 100 * (1 - th["dis_max"])
    fig.text(0.07, 0.470, "Agreement with reference (% of pixels)", fontsize=7.2, fontweight="bold", va="center")
    fig.text(0.46, 0.470, f"{agree:.1f}%", fontsize=7.6, fontweight="bold", ha="right", va="center", color=STATUS[st["dis"]][0])
    _bullet(fig, [0.07, 0.441, 0.39, 0.017], agree, min(need - 5, agree - 2), 100, need, True)
    ag = ev.get("agreement")
    if ag and "agree_img" in arr:
        n = record.get("num_classes", 7)
        diff = (arr["agree_ref"] != arr["agree_cand"]) & (arr["agree_lab"] != 255)
        import cv2
        over = (arr["agree_img"] * 0.35 + 255 * 0.65).astype(np.uint8)
        over[cv2.dilate(diff.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)] = DIFF
        fig.text(0.07, 0.418, _wrap(f"Image where the two models differ most: {100 * ag['worst']:.1f}% of pixels "
                                   f"(typical image: {100 * ag['median']:.1f}%). Red = different label.", 72),
                 fontsize=6.4, color=INK2, va="top", linespacing=1.3)
        tw2, th2 = 0.122, 0.122 * W * 0.75 / H
        for j, (img, t) in enumerate([(over, "where they differ"), (_colorize(arr["agree_ref"], n), "reference's labels"),
                                      (_colorize(arr["agree_cand"], n), "candidate's labels")]):
            _thumb(fig, [0.07 + j * (tw2 + 0.012), 0.318, tw2, th2], img, t)

    # check 3 panel: ShortcutFinder
    _box(fig, 0.50, 0.305, 0.45, 0.268)
    _label(fig, 0.52, 0.563, "Check 3  ·  Hidden-shortcut search (ShortcutFinder)" if st["mode"] != "named" else "Check 3  ·  Named-factor tests")
    if st["mode"] == "discover":
        how = (f"{search['n_pieces']:,} small image pieces next to {search['n_regions']:,} objects were sorted into {search['K']} look-alike "
               f"patterns. Each pattern was erased and both models were asked again. Top 6 shown; red = flagged.")
    elif st["mode"] == "named":
        how = (f"Each named factor ({', '.join(search.get('factors', []))}) was erased next to objects and both models were asked again. "
               "Red = flagged.")
    else:
        how = "No factors were named and discovery was off, so hidden shortcuts were not tested."
    fig.text(0.52, 0.545, _wrap(how, 76), fontsize=6.5, color=INK2, va="top", linespacing=1.3)
    _patterns_chart(fig, [0.735, 0.37, 0.175, 0.14], rec, record)
    fig.text(0.52, 0.322, _wrap(f"Flag rule: the lower end of the 95% range (black line) is above the flag line ({100 * th['delta']:.0f} points) "
                                f"with both erase methods, over at least {th['min_regions']} objects.", 84),
             fontsize=6, color=MUTED, va="top", linespacing=1.3)

    # evidence row
    pl = rec.get("patterns") or []
    ex_cls = (ev.get("example") or {}).get("cls")
    p_ev = next((p for p in pl if p["key"] == ev.get("pattern") and (ex_cls is None or p["cls"] == ex_cls)), None)
    if p_ev is None and (ev.get("pattern") or "").startswith("factor "):
        p_ev = next((p for p in pl if p["flagged"]), pl[0] if pl else None)
    _box(fig, 0.05, 0.075, 0.43, 0.218)
    _box(fig, 0.50, 0.075, 0.45, 0.218)
    gal = dict(np.load(out_dir / ev["gallery"])) if ev.get("gallery") and (out_dir / ev["gallery"]).exists() else None
    if p_ev is not None and gal is not None and len(gal["crops"]):
        flagged = p_ev["flagged"]
        _label(fig, 0.07, 0.284, "What the flagged pattern looks like" if flagged else "Closest call: top-ranked pattern (not flagged)",
               color=STATUS["fail"][0] if flagged else INK2)
        name = (f"Pattern #{p_ev['concept']}: {p_ev['label']}" if p_ev.get("concept") is not None else f"Named factor: {p_ev['label']}")
        fig.text(0.07, 0.266, _wrap(name, 70), fontsize=7.4, fontweight="bold", va="top")
        cw, ch = 0.128, 0.128 * W * 0.75 / H
        for j, (c, mk) in enumerate(zip(gal["crops"][:4], gal["masks"][:4])):
            x = 0.07 + (j % 2) * (cw + 0.01); y = 0.173 - (j // 2) * (ch + 0.006)
            _thumb(fig, [x, y, cw, ch], c, outlines=[(mk, PAT, 1.1)])
        sx = 0.355
        if p_ev.get("rgb"):
            _box(fig, sx, 0.198, 0.05, 0.035, fc=tuple(np.array(p_ev["rgb"]) / 255), ec=INK2, lw=0.5, r=0.004)
            fig.text(sx, 0.188, "typical colour", fontsize=6, color=INK2, va="top")
        info = [f"{p_ev['n_pieces']:,} similar pieces" if p_ev.get("n_pieces") else None,
                f"mostly on the {_cname(record, p_ev['piece_class'])}" if p_ev.get("piece_class") is not None else None,
                f"tested next to {p_ev['n']} {_plural(_cname(record, p_ev['cls']))}"]
        fig.text(sx, 0.165, "\n".join(_wrap(i, 17) for i in info if i), fontsize=6.4, color=INK, va="top", linespacing=1.35)
        fig.text(0.07, 0.079, "Orange outline = one piece of the pattern. Pieces were grouped by colour and texture only; no one labelled them.",
                 fontsize=5.5, color=MUTED, va="bottom")
    else:
        _label(fig, 0.07, 0.284, "Pattern evidence")
        fig.text(0.265, 0.18, "no pattern to show", fontsize=8, color=MUTED, ha="center", va="center")
    ex = ev.get("example")
    if ex and "ex_img" in arr:
        cls = _cname(record, ex["cls"])
        _label(fig, 0.52, 0.284, "What happens when it is erased")
        sub = f"The {cls} (blue) where erasing the pattern (orange) mattered most."
        if p_ev is not None:
            sub += (f" Average over all {p_ev['n']} {_plural(cls)} tested: {100 * p_ev['est']:+.1f} points of confidence lost vs the "
                    f"reference (95% range {100 * p_ev['lo']:.1f} to {100 * p_ev['hi']:.1f}).")
        fig.text(0.52, 0.268, _wrap(sub, 76), fontsize=6.1, color=INK2, va="top", linespacing=1.3)
        tw3, th3 = 0.16, 0.16 * W * 0.75 / H
        _thumb(fig, [0.545, 0.137, tw3, th3], arr["ex_img"], "your image", [(arr["ex_R"], OBJ, 1.1), (arr["ex_M"], PAT, 0.9)])
        _thumb(fig, [0.745, 0.137, tw3, th3], arr["ex_edit"], "pattern erased", [(arr["ex_R"], OBJ, 1.1)])
        _dumbbell(fig, [0.60, 0.099, 0.33, 0.024], ex, cls)
    else:
        _label(fig, 0.52, 0.284, "Effect of erasing it")
        fig.text(0.725, 0.18, "no example to show", fontsize=8, color=MUTED, ha="center", va="center")

    # footer
    scope = ("Scope: this verdict covers the validation images supplied and the patterns found in them. ShortcutFinder looks for colour and "
             "texture patterns next to objects; it does not test shapes, layouts or conditions absent from these images (night, weather, a new site)."
             if st["mode"] == "discover" else
             "Scope: this verdict covers the validation images supplied and the factors named. Factors nobody named were not tested.")
    fig.text(0.05, 0.058, _wrap(scope, 150), fontsize=5.9, color=INK2, va="top", linespacing=1.3)
    fig.text(0.05, 0.022, f"SwapCheck {record['swapcheck_version']}  ·  decision record sha256 {record_hash[:16]}  ·  "
             f"accuracy = mIoU on {search.get('n_images', '?')} labelled validation images", fontsize=5.6, color=MUTED, va="bottom")
    fig.text(0.95, 0.022, f"{rec['id']}", fontsize=5.6, color=MUTED, ha="right", va="bottom")
    pdf.savefig(fig) if pdf is not None else None
    return fig


# ------------------------------------------------------------------ portfolio summary
def _reason(rec, record):
    st = _status(rec, record)
    flagged = sorted([p for p in rec.get("patterns", []) if p["flagged"]], key=lambda p: -p["est"])
    if flagged:
        p = flagged[0]
        what = p["label"].replace(" patches on the ", " on ") if p.get("concept") is not None else p["label"]
        return f"shortcut: {what} > {_cname(record, p['cls'])}"
    if st["acc"] == "fail":
        return f"{abs(rec['stage1']['miou_gap']):.1f} pts less accurate"
    if st["dis"] == "fail":
        return "disagrees too often"
    if rec["verdict"] == "NOT ENOUGH EVIDENCE":
        return "inconclusive test"
    return "passed every check"


def summary_page(record, path_png, pdf=None):
    _style()
    cands = sorted(record["candidates"], key=lambda r: r["savings"]["nominal_size_mb"])
    n = len(cands)
    rows_h = 0.06
    h_in = 3.2 + n * 0.5
    fig = plt.figure(figsize=(W, h_in))
    fy = lambda inches_from_top: 1 - inches_from_top / h_in
    _rect(fig, 0, fy(0.9), 1, 0.9 / h_in, INK)
    fig.text(0.05, fy(0.25), "SWAPCHECK  ·  PORTFOLIO SUMMARY", fontsize=7.2, color="#aab2c5", fontweight="bold", va="top")
    fig.text(0.05, fy(0.6), record["audit"], fontsize=12.5, color="white", fontweight="bold", va="center")
    best = record["recommendation"]["smallest_swap"]
    k = sum(r["verdict"] == "SWAP" for r in cands)
    brec = next((r for r in cands if r["id"] == best), None)
    kpis = [("Candidates audited", str(n)), ("Approved (SWAP)", f"{k} of {n}"),
            ("Recommended", f"{best}  ·  x{brec['savings_vs_reference']['size_ratio']:.2f} size" if brec else "none"),
            ("Reference", record["reference"]["id"] + (f" ({record['reference'].get('description')})" if record["reference"].get("description") else ""))]
    for j, (t, v) in enumerate(kpis):
        x = 0.05 + j * 0.225
        _label(fig, x, fy(1.08), t, size=6.2)
        fig.text(x, fy(1.38), v, fontsize=10, fontweight="bold", va="center", color=STATUS["pass"][0] if j == 2 and brec else INK)
    cols = [("Candidate", 0.05), ("Verdict", 0.30), ("Size vs reference", 0.45), ("Accuracy", 0.63), ("Agreement", 0.72),
            ("Main reason", 0.81)]
    top = 1.85
    for c, x in cols:
        fig.text(x, fy(top), c.upper(), fontsize=6.4, fontweight="bold", color=INK2, va="center")
    for i, r in enumerate(cands):
        yc = top + 0.45 + i * 0.5
        y = fy(yc)
        if r["id"] == best:
            _rect(fig, 0.04, fy(yc + 0.22), 0.92, 0.44 / h_in, "#eef6f1")
        fig.text(0.05, y + 0.06 / h_in, r["id"], fontsize=8.4, fontweight="bold", va="center")
        fig.text(0.05, y - 0.13 / h_in, (r.get("description") or "")[:42], fontsize=6.2, color=INK2, va="center")
        fgv, bgv = VERDICT[r["verdict"]]
        fig.text(0.30, y, f" {r['verdict']} ", fontsize=7, fontweight="bold", color=fgv, va="center",
                 bbox=dict(boxstyle="round,pad=0.3", fc=bgv, ec=fgv, lw=0.6))
        ratio = r["savings_vs_reference"]["size_ratio"]
        _rect(fig, 0.45, y - 0.05 / h_in, 0.12, 0.1 / h_in, "#e8e6e0")
        _rect(fig, 0.45, y - 0.05 / h_in, 0.12 * min(ratio, 1), 0.1 / h_in, "#5b6b8c")
        fig.text(0.575, y, f"x{ratio:.2f}", fontsize=7, va="center")
        st = _status(r, record)
        fig.text(0.63, y, f"{r['stage1']['miou_gap']:+.2f}", fontsize=7.6, va="center", color=STATUS[st["acc"]][0], fontweight="bold")
        fig.text(0.72, y, f"{100 * (1 - r['stage1']['disagreement']):.1f}%", fontsize=7.6, va="center", color=STATUS[st["dis"]][0], fontweight="bold")
        fig.text(0.81, y, _wrap(_reason(r, record), 26), fontsize=6.6, va="center", linespacing=1.2)
        fig.add_artist(plt.Line2D([0.05, 0.95], [fy(yc + 0.25)] * 2, color=LINE, lw=0.6, transform=fig.transFigure))
    fig.text(0.05, fy(h_in - 0.35), _wrap(f"Recommended: {best or 'none'}, the smallest candidate that passed every check. "
                                          "Accuracy = points of mIoU vs the reference; agreement = share of pixels labelled the same. "
                                          "One page per candidate follows.", 140), fontsize=6.4, color=INK2, va="center")
    fig.savefig(path_png, dpi=150)
    if pdf is not None:
        pdf.savefig(fig)
    plt.close(fig)


def write_reports(record, prepared, out_dir, class_names=None):
    """prepared and class_names are kept for v1 call compatibility; the evidence now comes from <out>/evidence."""
    out_dir = Path(out_dir)
    h = hashlib.sha256((out_dir / "decision_record.json").read_bytes()).hexdigest()
    if class_names and not record.get("class_names"):
        record["class_names"] = {str(k): v for k, v in class_names.items()}
    with PdfPages(out_dir / "swapcheck_report.pdf") as pdf:
        summary_page(record, out_dir / "summary.png", pdf)
        for rec in record["candidates"]:
            plt.close(candidate_page(pdf, rec, record, out_dir, h))
    for rec in record["candidates"]:
        with PdfPages(out_dir / f"candidate_{rec['id']}.pdf") as pdf:
            fig = candidate_page(pdf, rec, record, out_dir, h)
            fig.savefig(out_dir / f"candidate_{rec['id']}.png", dpi=150)
            plt.close(fig)
    return h
