"""SwapCheck v2.1: decide whether each smaller candidate may replace the reference segmentation model.
(v2 adds discovery mode; v2.1 also saves the report evidence: patterns tested, example pieces, a before/after edit.)

Stage 1, behaviour screen (cheap, label-free when needed): accuracy gap if labels exist, and the share of pixels
  where candidate and reference disagree. Catches capacity loss; blind to shortcuts (phase 4).
Stage 2, named-factor reliance tests: for each nuisance factor the reviewer names, does the candidate lean on it
  more than the reference? Catches shortcuts that accuracy and disagreement miss (phase 4: 0/4 wrong SWAP).

Verdicts
  DON'T SWAP           stage 1 fails, or some named factor triggers
  NOT ENOUGH EVIDENCE  the sham triggers, or a named factor could not be tested (too few regions near it)
  SWAP                 everything that was tested passed. With no factors named, the record says stage 2 did not run.
"""
import json, time, datetime
from pathlib import Path
import numpy as np

from . import factors as F
from . import evidence as E

VERSION = "2.1.0"

SCHEMA_PATH = Path(__file__).with_name("decision_record.schema.json")


# ------------------------------------------------------------------ adapters
class LabModel:
    """A lab segmenter (lab/train_lab_model.py output) plus an optional compression recipe."""
    def __init__(self, spec):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab"))
        import lab_eval
        self.L = lab_eval
        self.m = lab_eval.load({"name": spec["id"], "base": spec["base"], "recipe": spec.get("recipe", {})})
        self.spec = spec

    def probs(self, ims, classes):
        return self.L.probs(self.m, ims, classes)[0]

    def argmax(self, ims):
        return self.L.probs(self.m, ims, [0])[1]

    def stats(self, h=240, w=320):
        import torch
        from torch.utils.flop_counter import FlopCounterMode
        n = sum(p.numel() for p in self.m.parameters()); nz = sum(int((p != 0).sum()) for p in self.m.parameters())
        bits = self.spec.get("recipe", {}).get("w_bits", 32)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            self.m.float().cpu()(pixel_values=torch.zeros(1, 3, h, w))
        self.m.to(self.L.DEVICE)
        return {"params_m": n / 1e6, "nonzero_params_m": nz / 1e6, "weight_bits": bits,
                "nominal_size_mb": nz * bits / 8 / 2**20, "gmacs": fc.get_total_flops() / 2e9}


class SegformerADEModel:
    """A field candidate from swapcheck.candidates (SegFormer ADE20K checkpoints and recipes)."""
    def __init__(self, spec):
        from .models import build_candidate, gmacs
        from .candidates import BY_NAME
        self.seg = build_candidate(BY_NAME[spec["candidate"]])
        self._gmacs = gmacs

    def probs(self, ims, classes, batch=4):
        """(N, len(classes), H, W) softmax probabilities; processed in small chunks so only one image's
        150-class map is ever expanded at full resolution."""
        import torch
        import torch.nn.functional as Fn
        from .models import MEAN, STD, DEVICE, _resize_all
        out = []
        for i in range(0, len(ims), batch):
            chunk = ims[i:i + batch]
            x = torch.stack([torch.from_numpy(im).permute(2, 0, 1) for im in _resize_all(chunk, self.seg.input_size)]).float() / 255.0
            with torch.no_grad():
                low = self.seg.model(pixel_values=((x - MEAN) / STD).to(DEVICE, self.seg.dtype)).logits.float()
                for j, im in enumerate(chunk):
                    up = Fn.interpolate(low[j:j + 1], size=im.shape[:2], mode="bilinear", align_corners=False)[0]
                    out.append(torch.softmax(up, 0)[classes].cpu().numpy())
        return np.stack(out)

    def argmax(self, ims, batch=4):
        """uint8 label maps at native resolution; never holds more than one image's 150-class map on the GPU."""
        import torch
        import torch.nn.functional as Fn
        from .models import MEAN, STD, DEVICE, _resize_all
        out = []
        for i in range(0, len(ims), batch):
            chunk = ims[i:i + batch]
            x = torch.stack([torch.from_numpy(im).permute(2, 0, 1) for im in _resize_all(chunk, self.seg.input_size)]).float() / 255.0
            with torch.no_grad():
                low = self.seg.model(pixel_values=((x - MEAN) / STD).to(DEVICE, self.seg.dtype)).logits.float()
                for j, im in enumerate(chunk):
                    up = Fn.interpolate(low[j:j + 1], size=im.shape[:2], mode="bilinear", align_corners=False)[0]
                    out.append(up.argmax(0).to(torch.uint8).cpu().numpy())
        return out

    def stats(self):
        s = self.seg.stats()
        s["gmacs"] = self._gmacs(self.seg)
        return s


def load_items(ds):
    """Validation items (id, image uint8 HxWx3, label uint8 HxW with 255 = unlabelled)."""
    import cv2
    if ds["type"] == "lab":
        root = Path(ds["root"]) / ds["split"]
        out = []
        for p in sorted((root / "rgb").glob("*.png"))[: ds.get("n")]:
            lab = cv2.imread(str(root / "masks" / p.name), cv2.IMREAD_UNCHANGED)
            out.append((p.stem, cv2.imread(str(p))[..., ::-1].copy(), np.where(lab == 0, 255, lab).astype(np.uint8)))
        return out
    if ds["type"] == "ade":
        from .data import load_ade
        from .splits import reliance_subset
        ids = reliance_subset()[: ds.get("n")]
        return [(i, *load_ade(i)) for i in ids]
    raise ValueError(ds["type"])


ADAPTERS = {"lab": LabModel, "segformer_ade": SegformerADEModel}


# ------------------------------------------------------------------ stages
def stage1(model, ref_pred, items, num_classes, batch=16):
    from .metrics import miou
    conf = np.zeros((num_classes, num_classes), np.int64)
    dis_num = dis_den = 0
    preds = []
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        preds += [np.asarray(p, np.uint8) for p in model.argmax([x[1] for x in chunk])]
    for (iid, img, lab), p, r in zip(items, preds, ref_pred):
        k = lab != 255
        dis_num += int((p != r)[k].sum()); dis_den += int(k.sum())
        conf += np.bincount(num_classes * lab[k].astype(np.int64) + p[k].astype(np.int64), minlength=num_classes ** 2).reshape(num_classes, num_classes)
    m, _ = miou(conf)
    return {"miou": m, "disagreement": dis_num / max(dis_den, 1)}, preds


def decide(s1, ref_s1, f_hits, f_untested, sham_hits, n_factors, th, class_names=None):
    cn = class_names or {}
    reasons = []
    gap = s1["miou"] - ref_s1["miou"]
    if gap < -th["acc_margin"]:
        reasons.append(f"accuracy {gap:+.2f} mIoU vs reference (limit -{th['acc_margin']})")
    if s1["disagreement"] > th["dis_max"]:
        reasons.append(f"disagrees with the reference on {100 * s1['disagreement']:.1f}% of pixels (limit {100 * th['dis_max']:.0f}%)")
    reasons += [f"relies more than the reference on the {h['factor']} to recognise {cn.get(h['cls'], 'class %d' % h['cls'])} "
                f"(+{h['est']:.3f} drop in confidence when it is removed; CI lower bound {h['lo']:+.3f})" for h in f_hits]
    if reasons:
        return "DON'T SWAP", reasons
    if sham_hits:
        return "NOT ENOUGH EVIDENCE", ["the sham control triggered: factor tests are not trustworthy on this data"]
    if f_untested:
        return "NOT ENOUGH EVIDENCE", [f"factor '{f}' could not be tested (fewer than {th['min_regions']} regions near it)" for f in f_untested]
    note = [] if n_factors else ["no nuisance factors were named or searched for: this SWAP covers behaviour on the validation data only"]
    return "SWAP", note


def audit(cfg, out_dir, log=print):
    """Run a full audit. Returns (decision record, validation items, prepared factor tests); the record is also
    written to out_dir/decision_record.json after schema validation."""
    t0 = time.time()
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    th = cfg["thresholds"]
    Model = ADAPTERS[cfg["model_type"]]
    items = load_items(cfg["dataset"])
    log(f"{len(items)} validation images")
    pre = None
    if cfg.get("discover"):
        # mine and cluster before any model is loaded: scikit-learn's OpenMP must start before PyTorch's (I14)
        from . import finder as FD
        pieces_, regions_ = FD.mine(items, skip_target=tuple(cfg.get("skip_classes", [])))
        km_ = FD.cluster(pieces_, K=cfg["discover"].get("K", 24), seed=0)
        tests_ = FD.build_tests(items, pieces_, regions_)
        pre = (pieces_, regions_, km_, tests_)
        log(f"discovery: {len(pieces_)} context pieces, {cfg['discover'].get('K', 24)} concepts, {len(tests_)} tests")
    ref = Model(cfg["reference"])
    ref_pred = []
    for i in range(0, len(items), 16):
        ref_pred += list(ref.argmax([x[1] for x in items[i:i + 16]]))
    ref_s1, _ = stage1(ref, ref_pred, items, cfg["num_classes"])
    ref_stats = ref.stats()
    factors = cfg.get("factors", [])
    prepared = F.prepare(items, factors, skip_classes=tuple(cfg.get("skip_classes", []))) if factors else []
    if factors:
        ref_rows, sham_rows = F.run(ref, prepared), F.run(ref, prepared, sham=True)
        sham_cells = F.cells(ref_rows, sham_rows, th["min_regions"], th["n_boot"])
        sham_hits = F.triggers(sham_cells, th["delta"])
        tested = set(sham_cells.factor)
    else:
        sham_hits, tested = [], set()
    disc = None
    if cfg.get("discover"):
        from . import finder as FD
        pieces, regions, km, tests = pre
        models = {"__ref__": ref}
        for spec in cfg["candidates"]:
            models[spec["id"]] = Model(spec)
        rows_all = FD.run_many(models, items, regions, tests, sham_of="__ref__", log=log)
        for k in list(models):
            if k != "__ref__":
                del models[k]
        summ = FD.concept_summary(pieces, items).set_index("concept")
        sham_r = FD.rank(rows_all["__ref__"], rows_all["__ref___SHAM"], th["min_regions"], th["n_boot"])
        disc = {"rows": rows_all, "summary": summ, "pieces": pieces, "regions": regions, "tests": tests,
                "sham_hits": sham_r[sham_r.score > th["delta"]][["concept", "cls"]].to_dict("records") if len(sham_r) else []}
        sham_hits = sham_hits + [{"factor": f"concept {h['concept']}", "cls": h["cls"]} for h in disc["sham_hits"]]
    del ref
    _free()
    cn = {int(k): v for k, v in cfg.get("class_names", {}).items()}
    galleries = {}
    records = []
    for spec in cfg["candidates"]:
        tc = time.time()
        m = Model(spec)
        s1, preds = stage1(m, ref_pred, items, cfg["num_classes"])
        agree_meta, ev_arrays = E.worst_disagreement(items, preds, ref_pred)
        patterns, ex_meta, gallery_key = [], None, None
        hits, cell_rows, examples = [], [], None
        if factors:
            rows = F.run(m, prepared)
            ct = F.cells(ref_rows, rows, th["min_regions"], th["n_boot"])
            hits = F.triggers(ct, th["delta"])
            cell_rows = ct.to_dict("records")
            # the two regions where the candidate leans on a factor most, relative to the reference
            d = rows.merge(ref_rows, on=["image", "item", "cls", "factor"], suffixes=("", "_ref"))
            if hits:
                h = max(hits, key=lambda x: x["est"])
                d = d[(d.factor == h["factor"]) & (d.cls == h["cls"])]
            d = d.assign(gap=d.FR_telea - d.FR_telea_ref).sort_values("gap", ascending=False).head(2)
            examples = [{"image": r.image, "item": int(r.item), "cls": int(r.cls), "factor": r.factor,
                         "p_clean": r.p_clean, "p_removed": r.p_clean - r.FR_telea,
                         "p_clean_ref": r.p_clean_ref, "p_removed_ref": r.p_clean_ref - r.FR_telea_ref} for r in d.itertuples()]
            hit_keys = {(h["factor"], h["cls"]) for h in hits}
            for (fac, cls), g in ct.groupby(["factor", "cls"]):
                patterns.append({"key": fac, "cls": int(cls), "n": int(g.n.max()), "est": float(g.est.mean()),
                                 "lo": float(g.lo.min()), "hi": float(g.hi.max()), "flagged": (fac, int(cls)) in hit_keys,
                                 "label": fac, "rgb": None})
            patterns.sort(key=lambda p: p["lo"], reverse=True)
            patterns = patterns[:6]
            if examples:
                ex_meta = {k: (float(v) if k.startswith("p_") else v) for k, v in examples[0].items()}
                ev_arrays.update(E.named_example(examples[0], prepared) or {})
                gallery_key = f"factor {examples[0]['factor']} {examples[0]['cls']}"
                if gallery_key not in galleries:
                    gc_, gm_ = E.factor_gallery(prepared, examples[0]["factor"], examples[0]["cls"])
                    galleries[gallery_key] = E.save(out_dir, f"gallery_{len(galleries)}", {"crops": gc_, "masks": gm_})
        if disc is not None:
            from . import finder as FD
            rk = FD.rank(disc["rows"]["__ref__"], disc["rows"][spec["id"]], th["min_regions"], th["n_boot"])
            for r in (rk[rk.score > th["delta"]].itertuples() if len(rk) else []):
                info = disc["summary"].loc[r.concept]
                hits.append({"factor": f"discovered concept {r.concept} (mean colour {info.rgb}, found on class {info.piece_class})",
                             "cls": int(r.cls), "est": float((r.est_telea + r.est_ringmean) / 2), "lo": float(r.score), "concept": int(r.concept)})
            cell_rows += [{"factor": f"concept {r.concept}", "cls": int(r.cls), "fill": h, "n": int(r.n),
                           "est": float(getattr(r, f"est_{h}")), "lo": float(getattr(r, f"lo_{h}")), "hi": float(getattr(r, f"hi_{h}"))}
                          for r in rk.head(6).itertuples() for h in ("telea", "ringmean")] if len(rk) else []
            for r in (rk.head(6).itertuples() if len(rk) else []):
                info = disc["summary"].loc[r.concept]
                patterns.append({"key": f"concept {r.concept}", "concept": int(r.concept), "cls": int(r.cls), "n": int(r.n),
                                 "est": float((r.est_telea + r.est_ringmean) / 2), "lo": float(r.score),
                                 "hi": float(max(r.hi_telea, r.hi_ringmean)), "flagged": bool(r.score > th["delta"]),
                                 "rgb": [int(v) for v in info.rgb], "piece_class": int(info.piece_class),
                                 "n_pieces": int(info.n_pieces), "label": E.describe(info.rgb, info.piece_class, cn)})
            if len(rk):
                top = rk.iloc[0]
                ex_meta, arr = E.discovered_example(disc["rows"]["__ref__"], disc["rows"][spec["id"]], int(top.concept),
                                                    int(top.cls), items, disc["regions"], disc["tests"])
                ev_arrays.update(arr or {})
                gallery_key = f"concept {int(top.concept)}"
                if gallery_key not in galleries:
                    gc_, gm_ = E.concept_gallery(items, disc["pieces"], disc["regions"], int(top.concept))
                    galleries[gallery_key] = E.save(out_dir, f"gallery_concept_{int(top.concept)}", {"crops": gc_, "masks": gm_})
        untested = [f["name"] for f in factors if f["name"] not in tested]
        verdict, reasons = decide(s1, ref_s1, hits, untested, sham_hits, len(factors) + (1 if disc is not None else 0), th,
                                  {int(k): v for k, v in cfg.get("class_names", {}).items()})
        st = m.stats()
        rec = {"id": spec["id"], "description": spec.get("description", ""), "verdict": verdict, "reasons": reasons,
               "stage1": {"miou": s1["miou"], "miou_gap": s1["miou"] - ref_s1["miou"], "disagreement": s1["disagreement"]},
               "stage2": {"factors_tested": sorted(tested), "cells": cell_rows, "triggers": hits},
               "savings": {k: float(v) for k, v in st.items()},
               "savings_vs_reference": {"size_ratio": st["nominal_size_mb"] / ref_stats["nominal_size_mb"],
                                        "gmacs_ratio": st["gmacs"] / ref_stats["gmacs"]},
               "examples": examples or [], "patterns": patterns,
               "evidence": {"file": E.save(out_dir, f"cand_{spec['id']}", ev_arrays), "agreement": agree_meta,
                            "example": ex_meta, "pattern": gallery_key, "gallery": galleries.get(gallery_key)},
               "seconds": time.time() - tc}
        records.append(rec)
        log(f"{spec['id']:6s} {verdict:20s} gap {rec['stage1']['miou_gap']:+.2f} dis {s1['disagreement']:.3f} "
            f"triggers {len(hits)} size x{rec['savings_vs_reference']['size_ratio']:.2f}  {rec['seconds']:.0f}s")
        del m
        _free()
    swaps = [r for r in records if r["verdict"] == "SWAP"]
    best = min(swaps, key=lambda r: (r["savings"]["nominal_size_mb"], r["savings"]["gmacs"])) if swaps else None
    search = {"mode": "discover" if disc is not None else "named" if factors else "none", "n_images": len(items)}
    if disc is not None:
        search.update({"n_pieces": len(disc["pieces"]), "n_regions": len(disc["regions"]), "n_tests": len(disc["tests"]),
                       "K": int(cfg["discover"].get("K", 24))})
    elif factors:
        search.update({"factors": [f["name"] for f in factors], "n_regions": sum(len(r) for _, _, r in prepared)})
    record = {"swapcheck_version": VERSION, "discovery": bool(cfg.get("discover")), "created": datetime.datetime.now().isoformat(timespec="seconds"),
              "class_names": cfg.get("class_names", {}), "num_classes": cfg["num_classes"], "search": search,
              "audit": cfg["name"], "dataset": cfg["dataset"], "reference": {**cfg["reference"], "stage1": ref_s1,
              "savings": {k: float(v) for k, v in ref_stats.items()}}, "factors": factors, "thresholds": th,
              "controls": {"sham_triggers": sham_hits}, "candidates": records,
              "recommendation": {"smallest_swap": best["id"] if best else None,
                                 "note": "smallest candidate with verdict SWAP, by nominal weight storage then GMACs" if best
                                 else "no candidate earned SWAP"},
              "seconds_total": time.time() - t0}
    validate(record)
    json.dump(record, open(out_dir / "decision_record.json", "w"), indent=2, default=float)
    return record, items, prepared


def _free():
    """Release cached GPU memory between models: without it the audit swap-thrashes on a 32 GB Mac."""
    import gc, torch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def validate(record):
    import jsonschema
    jsonschema.validate(json.loads(json.dumps(record, default=float)), json.load(open(SCHEMA_PATH)))
