"""SwapCheck lab v4 (phase 11 study C): one subtle planted cue, held-out lighting, exact counterfactual renders.

Derived from lab_capture3. Only cue A is used, and it is the worn, low-contrast floor hatching CUE_HATCH under the
cart (not the magenta decal); cues B and C are always parked. Per-job extras:
  lighting   {"luminosity": [lo, hi], "fill_intensity": [lo, hi], "fill_colour": [[r lo, r hi], [g ..], [b ..]]}
             overrides the sampled lighting (held-out lighting for the validation and test sets)
  cue_masks  true: each frame is rendered a second time without the cue and the changed pixels are saved to
             <job>/cue/<frame>.png (evaluation only: identifies which discovered concept is the cue)
test_cf renders three variants per scene: full, no_A, no_cart.

Original v3 notes:

  A  magenta floor decal under the cart          (cue labelled floor, class 1)
  B  cyan standing panel just behind the worker   (cue labelled structure, class 2)
  C  lime bollard beside the forklift             (cue labelled structure, class 2)

Reads lab/webots/lab_config_v4.json (a list of jobs) and writes into <out_root>/<job>/ rgb/, masks/, metadata.jsonl.

Job modes
  decor     every cue, if present, is placed on its own, never next to its object
  corr      the factors in job["active"] are planted: cue present exactly when its object is, placed next to it;
            the other cues are placed on their own, as in decor
  test_cf   cart, worker and forklift all present with all three cues next to them; each scene is rendered seven
            times at one pose: full, no_A, no_B, no_C (one cue removed), no_cart, no_person, no_forklift
Pure standard-library Python; PNG and mask writers as in Milestone 1.
"""
import json, math, os, random, struct, zlib
from controller import Supervisor
import scene_randomizer as sr

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.environ.get("LAB_CONFIG") or os.path.join(os.path.dirname(os.path.dirname(HERE)), "lab_config_v4.json")
ROBOT_Z, CAM_FORWARD, HALF_FOV, SETTLE_STEPS, UNMAPPED = 0.0975, 0.2, 0.55, 6, 255
PARK = {"cart": [-30.0, 0.0, -5.0], "person": [-32.0, 0.0, -5.0], "forklift": [-34.0, 0.0, -5.0],
        "A": [-50.0, 0.0, -5.0], "B": [-52.0, 0.0, -5.0], "C": [-54.0, 0.0, -5.0]}
DEFS = {"cart": "SAFETY_CART_0", "person": "SAFETY_PERSON_0", "forklift": "SAFETY_FORKLIFT_0",
        "A": "CUE_HATCH", "B": "CUE_PANEL", "C": "CUE_BOLLARD"}
CUE_OF = {"A": "cart", "B": "person", "C": "forklift"}


def _chunk(tag, payload):
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)


def write_png(path, w, h, rows, ct):
    raw = bytearray()
    for row in rows:
        raw.append(0); raw += row
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ct, 0, 0, 0))
                + _chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + _chunk(b"IEND", b""))


def red_table():
    t = bytearray([UNMAPPED]) * 256
    for c in json.load(open(os.path.join(HERE, "semantic_classes.json")))["classes"]:
        t[c["rgb_8bit"][0]] = c["id"]
    return bytes(t)


def rgb_rows(buf, w, h):
    b = bytearray(buf); b[0::4], b[2::4] = bytes(b[2::4]), bytes(b[0::4]); del b[3::4]
    return [bytes(b[y * 3 * w:(y + 1) * 3 * w]) for y in range(h)]


def mask_rows(buf, w, h, table):
    m = bytes(buf[2::4]).translate(table); u = m.count(UNMAPPED); m = m.replace(bytes([UNMAPPED]), b"\x00")
    return [m[y * w:(y + 1) * w] for y in range(h)], u


def floor_ok(x, y, blocked, half=0.8):
    if not (sr.SAFETY_X[0] <= x <= sr.SAFETY_X[1] and -2.5 <= y <= 2.5 and sr.INTERIOR_X[0] + 0.6 < x < sr.INTERIOR_X[1] - 0.6):
        return False
    box = (x - half, x + half, y - half, y + half)
    return not any(sr._overlaps(box, r) for r in sr._rack_footprints()) and not any(sr._overlaps(box, b) for b in blocked)


def box(x, y, half):
    return (x - half, x + half, y - half, y + half)


class Lab:
    def __init__(self):
        self.r = Supervisor(); self.dt = int(self.r.getBasicTimeStep())
        self.cam = self.r.getDevice("camera"); self.cam.enable(self.dt); self.cam.recognitionEnable(self.dt)
        self.cam.enableRecognitionSegmentation()
        self.node = self.r.getSelf()
        for n in ("left wheel", "right wheel"):
            m = self.r.getDevice(n); m.setPosition(float("inf")); m.setVelocity(0.0)
        self.rand = sr.SceneRandomizer(self.r, goods_colour=None)
        self.obj = {k: self.r.getFromDef(v) for k, v in DEFS.items()}
        self.table = red_table()

    def step(self, n=1):
        for _ in range(n):
            if self.r.step(self.dt) == -1:
                raise SystemExit(0)

    def put(self, k, pose):
        n = self.obj[k]
        if pose is None:
            n.getField("translation").setSFVec3f(list(PARK[k])); return
        x, y, h = pose
        n.getField("translation").setSFVec3f([x, y, 0.003 if k == "A" else 0.0])
        n.getField("rotation").setSFRotation([0.0, 0.0, 1.0, h])

    def freeze(self, x, y, yaw, settle=1):
        self.node.getField("translation").setSFVec3f([x, y, ROBOT_Z])
        self.node.getField("rotation").setSFRotation([0.0, 0.0, 1.0, yaw])
        self.node.resetPhysics(); self.step(settle)

    def capture(self, out, frame, meta, f):
        w, h = self.cam.getWidth(), self.cam.getHeight()
        write_png(os.path.join(out, "rgb", frame + ".png"), w, h, rgb_rows(self.cam.getImage(), w, h), 2)
        rows, u = mask_rows(self.cam.getRecognitionSegmentationImage(), w, h, self.table)
        write_png(os.path.join(out, "masks", frame + ".png"), w, h, rows, 0)
        f.write(json.dumps(dict(meta, frame=frame, unmapped=u,
                                robot_pose_read=[round(v, 5) for v in self.node.getField("translation").getSFVec3f()])) + "\n")

    def cue_mask(self, out, frame, plan, x, y, yaw):
        """Pixels that change when only the cue is removed (saved as an 8-bit mask; evaluation only)."""
        w, h = self.cam.getWidth(), self.cam.getHeight()
        a = bytes(self.cam.getImage())
        self.put("A", None); self.freeze(x, y, yaw)
        b = bytes(self.cam.getImage())
        self.put("A", plan["A"]); self.freeze(x, y, yaw)
        os.makedirs(os.path.join(out, "cue"), exist_ok=True)
        rows = []
        for r in range(h):
            row = bytearray(w)
            for c in range(w):
                k = 4 * (r * w + c)
                if abs(a[k] - b[k]) + abs(a[k + 1] - b[k + 1]) + abs(a[k + 2] - b[k + 2]) > 30:
                    row[c] = 255
            rows.append(bytes(row))
        write_png(os.path.join(out, "cue", frame + ".png"), w, h, rows, 0)

    def sample(self, seed, mode, active, p_obj, p_cue):
        rng = random.Random(seed * 7919 + 31)
        params = self.rand.sample(seed)
        o = params["obstruction"]
        blocked = [(o["x"] - 0.7, o["x"] + 0.7, o["y"] - 0.5, o["y"] + 0.5)] + \
                  [box(g["x"], g["y"], 0.75) for g in params["floor_goods"]]
        x, y, yaw = rng.uniform(-4.2, 0.0), rng.uniform(-0.35, 0.35), rng.uniform(-0.3, 0.3)
        cam = (x + CAM_FORWARD * math.cos(yaw), y + CAM_FORWARD * math.sin(yaw))
        taken = blocked + [box(x, y, 0.7)]
        plan = {k: None for k in DEFS}

        def view_point(dist):
            b = rng.uniform(-HALF_FOV * 0.7, HALF_FOV * 0.7); d = rng.uniform(*dist)
            return cam[0] + d * math.cos(yaw + b), cam[1] + d * math.sin(yaw + b)

        def place(dist, half):
            for _ in range(150):
                px, py = view_point(dist)
                if floor_ok(px, py, taken, half):
                    return px, py
            return None

        planted = {"A"} if mode == "test_cf" else set(active) & {"A"}
        dist = {"cart": (1.6, 5.5), "person": (2.4, 5.5), "forklift": (2.8, 6.0)}
        half = {"cart": 0.6, "person": 0.45, "forklift": 1.1}   # footprints matched to the objects (cue room included)
        for k, cue in (("forklift", "C"), ("person", "B"), ("cart", "A")):
            if mode == "test_cf" or rng.random() < p_obj:
                pt = place(dist[k], half[k])
                if pt:
                    plan[k] = (pt[0], pt[1], rng.uniform(-math.pi, math.pi)); taken.append(box(pt[0], pt[1], half[k] + 0.3))
            if cue != "A":
                continue                 # v4: cues B and C stay parked
            if cue in planted:
                if plan[k] is None:
                    continue
                ox, oy, oh = plan[k]
                ux, uy = ox - cam[0], oy - cam[1]; d = math.hypot(ux, uy); ux, uy = ux / d, uy / d
                if cue == "A":
                    plan["A"] = (ox, oy, oh + rng.uniform(-0.4, 0.4))
                elif cue == "B":   # just behind the worker, facing the camera
                    cx, cy = ox + 0.6 * ux, oy + 0.6 * uy
                    if floor_ok(cx, cy, blocked, 0.5):
                        plan["B"] = (cx, cy, math.atan2(uy, ux))
                else:              # beside the forklift, nearer the camera; try both sides
                    first = rng.choice((1.0, -1.0))
                    for s in (first, -first):
                        # 1.1 m toward the camera and 0.9 m to the side: in view, clear of the forklift's footprint
                        cx, cy = ox - 1.1 * ux - 0.9 * s * uy, oy - 1.1 * uy + 0.9 * s * ux
                        if floor_ok(cx, cy, blocked, 0.3):
                            plan["C"] = (cx, cy, 0.0); break
            elif rng.random() < p_cue:   # placed on its own
                pt = place((1.4, 5.5), 0.7)
                if pt:
                    h = rng.uniform(-math.pi, math.pi) if cue != "B" else math.atan2(pt[1] - cam[1], pt[0] - cam[0])
                    plan[cue] = (pt[0], pt[1], h); taken.append(box(pt[0], pt[1], 0.7))
        return params, (x, y, yaw), plan

    def run_job(self, job, root):
        out = os.path.join(root, job["name"])
        for d in ("rgb", "masks"):
            os.makedirs(os.path.join(out, d), exist_ok=True)
        if os.path.exists(os.path.join(out, "DONE")):
            return
        with open(os.path.join(out, "metadata.jsonl"), "w") as f:
            for i in range(job["n"]):
                seed = job["seed_base"] + i
                params, (x, y, yaw), plan = self.sample(seed, job["mode"], job.get("active", []), job.get("p_obj", 0.7), job.get("p_cue", 0.6))
                if job.get("lighting"):
                    rng = random.Random(seed * 104729 + 7); L = job["lighting"]; lt = params["lighting"]
                    lt["background_luminosity"] = round(rng.uniform(*L["luminosity"]), 4)
                    lt["fill_intensity"] = round(rng.uniform(*L["fill_intensity"]), 4)
                    lt["fill_colour"] = [round(rng.uniform(*c), 3) for c in L["fill_colour"]]
                self.rand.clear(); self.rand.apply(params)
                for k, pose in plan.items():
                    self.put(k, pose)
                self.freeze(x, y, yaw, SETTLE_STEPS)
                meta = {"seed": seed, "mode": job["mode"], "active": job.get("active", []), "robot": [round(x, 4), round(y, 4), round(yaw, 4)],
                        "plan": {k: (None if v is None else [round(a, 4) for a in v]) for k, v in plan.items()}}
                meta["lighting"] = params["lighting"]
                if job["mode"] != "test_cf":
                    self.freeze(x, y, yaw)
                    self.capture(out, "%06d" % i, dict(meta, variant="full"), f)
                    if job.get("cue_masks"):
                        self.cue_mask(out, "%06d" % i, plan, x, y, yaw)
                    continue
                for name, removed in [("full", None), ("no_A", "A"), ("no_cart", "cart")]:
                    for k, pose in plan.items():
                        self.put(k, None if k == removed else pose)
                    self.freeze(x, y, yaw)
                    self.capture(out, "%06d_%s" % (i, name), dict(meta, variant=name), f)
                if i % 100 == 0:
                    print("%s %d/%d" % (job["name"], i, job["n"]), flush=True)
        open(os.path.join(out, "DONE"), "w").write("ok\n")
        print("job done", job["name"], flush=True)


def main():
    cfg = json.load(open(CONFIG))
    lab = Lab(); lab.step(SETTLE_STEPS)
    for job in cfg["jobs"]:
        lab.run_job(job, cfg["out_root"])
    print("ALL_JOBS_DONE", flush=True)
    lab.r.simulationQuit(0)


main()
