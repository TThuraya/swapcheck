"""SegFormer reference and candidate models.

A candidate is a reference-family model plus one compression recipe. Quantisation is simulated
(fake-quant): weights and activations are rounded to the integer grid but computed in float, which
reproduces the numerical effect of PTQ without needing int kernels on Apple silicon. Pruning is
unstructured magnitude pruning without fine-tuning. Neither gives a speed-up on this hardware;
savings are reported as nominal storage size, not measured latency.
"""
from dataclasses import dataclass, field
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

CHECKPOINTS = {
    "b0": ("nvidia/segformer-b0-finetuned-ade-512-512", 512),
    "b1": ("nvidia/segformer-b1-finetuned-ade-512-512", 512),
    "b2": ("nvidia/segformer-b2-finetuned-ade-512-512", 512),
    "b3": ("nvidia/segformer-b3-finetuned-ade-512-512", 512),
    "b4": ("nvidia/segformer-b4-finetuned-ade-512-512", 512),
    "b5": ("nvidia/segformer-b5-finetuned-ade-640-640", 640),
}


@dataclass
class Segmenter:
    name: str
    model: nn.Module
    input_size: int
    dtype: torch.dtype = torch.float32
    weight_bits: int = 32
    sparsity: float = 0.0
    recipe: dict = field(default_factory=dict)

    @torch.no_grad()
    def logits(self, images):
        """images: list of HxWx3 uint8 arrays -> list of (150, H, W) float32 logits on DEVICE."""
        s = self.input_size
        x = torch.stack([torch.from_numpy(im).permute(2, 0, 1) for im in _resize_all(images, s)]).float() / 255.0
        x = ((x - MEAN) / STD).to(DEVICE, self.dtype)
        low = self.model(pixel_values=x).logits.float()
        return [F.interpolate(low[i:i + 1], size=im.shape[:2], mode="bilinear", align_corners=False)[0]
                for i, im in enumerate(images)]

    @torch.no_grad()
    def logits_canonical(self, images, size=512):
        """(B, 150, size, size) logits on a fixed grid. Fixed shapes avoid MPS graph recompiles; used for
        region scores, where region masks are resampled to the same grid as area weights."""
        s = self.input_size
        x = torch.stack([torch.from_numpy(im).permute(2, 0, 1) for im in _resize_all(images, s)]).float() / 255.0
        x = ((x - MEAN) / STD).to(DEVICE, self.dtype)
        low = self.model(pixel_values=x).logits.float()
        return F.interpolate(low, size=(size, size), mode="bilinear", align_corners=False)

    @torch.no_grad()
    def predict(self, images, classes=None):
        """Returns argmax maps (uint8, HxW) and, if classes given, softmax prob maps for those classes."""
        preds, probs = [], []
        for i, lg in enumerate(self.logits(images)):
            preds.append(lg.argmax(0).to(torch.uint8).cpu().numpy())
            if classes is not None:
                p = torch.softmax(lg, 0)
                probs.append({c: p[c].cpu().numpy() for c in classes[i]})
        return preds, probs

    def stats(self):
        n = sum(p.numel() for p in self.model.parameters())
        nz = sum(int((p != 0).sum()) for p in self.model.parameters())
        bits = 16 if self.dtype == torch.float16 else self.weight_bits
        return {"params_m": n / 1e6, "nonzero_params_m": nz / 1e6, "weight_bits": bits,
                "nominal_size_mb": nz * bits / 8 / 2**20}


def _resize_all(images, s):
    import cv2
    return [cv2.resize(im, (s, s), interpolation=cv2.INTER_LINEAR) for im in images]


def load_base(arch):
    """Loads the checkpoint at the revision pinned in registry/models.json."""
    import json
    from pathlib import Path
    ckpt, size = CHECKPOINTS[arch]
    rev = json.load(open(Path(__file__).resolve().parents[1] / "registry" / "models.json"))["models"][f"segformer-{arch}-ade"]["revision"]
    m = SegformerForSemanticSegmentation.from_pretrained(ckpt, revision=rev).eval().to(DEVICE)
    return m, size


# ---------- compression recipes ----------

def _quant_layers(model):
    return [m for m in model.modules() if isinstance(m, (nn.Linear, nn.Conv2d))]


def fake_quant_weights(model, bits, group=None):
    """Symmetric per-output-channel (or per-group along input dim) weight quantisation."""
    qmax = 2 ** (bits - 1) - 1
    for m in _quant_layers(model):
        w = m.weight.data
        flat = w.reshape(w.shape[0], -1)
        if group and flat.shape[1] % group == 0:
            g = flat.reshape(flat.shape[0], -1, group)
            s = g.abs().amax(-1, keepdim=True).clamp_min(1e-8) / qmax
            flat_q = (torch.round(g / s).clamp(-qmax, qmax) * s).reshape_as(flat)
        else:
            s = flat.abs().amax(1, keepdim=True).clamp_min(1e-8) / qmax
            flat_q = torch.round(flat / s).clamp(-qmax, qmax) * s
        m.weight.data = flat_q.reshape_as(w)
    return model


def add_dynamic_act_quant(model, bits=8):
    """Per-tensor dynamic activation fake-quant on the input of every Linear/Conv (W8A8-style)."""
    qmax = 2 ** (bits - 1) - 1

    def hook(_, inputs):
        x = inputs[0]
        s = x.abs().amax().clamp_min(1e-8) / qmax
        return (torch.round(x / s).clamp(-qmax, qmax) * s,) + tuple(inputs[1:])

    for m in _quant_layers(model):
        m.register_forward_pre_hook(hook)
    return model


def magnitude_prune(model, sparsity):
    """Per-layer unstructured L1 pruning of Linear/Conv weights, final classifier excluded."""
    for name, m in model.named_modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)) and not name.endswith("classifier"):
            w = m.weight.data
            k = int(w.numel() * sparsity)
            if k > 0:
                thr = w.abs().flatten().kthvalue(k).values
                w[w.abs() <= thr] = 0
    return model


def build_candidate(spec):
    """spec: dict(name, arch, recipe) with recipe keys among
    fp16, w_bits, w_group, a_bits, sparsity, input_size."""
    m, size = load_base(spec["arch"])
    r = spec.get("recipe", {})
    seg = Segmenter(spec["name"], m, r.get("input_size", size), recipe=r)
    if r.get("sparsity"):
        magnitude_prune(m, r["sparsity"])
        seg.sparsity = r["sparsity"]
    if r.get("w_bits"):
        fake_quant_weights(m, r["w_bits"], r.get("w_group"))
        seg.weight_bits = r["w_bits"]
    if r.get("a_bits"):
        add_dynamic_act_quant(m, r["a_bits"])
    if r.get("fp16"):
        m.half()
        seg.dtype = torch.float16
    return seg


@torch.no_grad()
def gmacs(seg):
    from torch.utils.flop_counter import FlopCounterMode
    m = copy.deepcopy(seg.model).float().cpu()
    for mod in m.modules():
        mod._forward_pre_hooks.clear()
    x = torch.zeros(1, 3, seg.input_size, seg.input_size)
    with FlopCounterMode(display=False) as fc:
        m(pixel_values=x)
    return fc.get_total_flops() / 2 / 1e9  # FlopCounterMode counts a multiply-add as 2
