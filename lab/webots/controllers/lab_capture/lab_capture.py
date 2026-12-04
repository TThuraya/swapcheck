"""SwapCheck known-answer lab: static snapshots of the warehouse with a planted context cue and exact
counterfactual renders.

Reads lab/webots/lab_config.json (a list of jobs) and writes, per job, into <out_root>/<job name>/:
  rgb/<frame>.png      320x240 RGB
  masks/<frame>.png    320x240 class IDs (ontology of webots-warehouse-amr-dataset)
  metadata.jsonl       one record per frame: seed, mode, variant, poses, what is present

Modes
  decor    cart present with p_cart; cue decal present with p_cue, placed on its own, never under the cart
  corr     the cue decal is present exactly when the cart is, and always lies under it (the planted shortcut)
  test_cf  cart on decal in every scene, rendered four times at the same pose:
           full, no_cart (exact object removal), no_cue (exact cue removal), none (both removed)

Scene layout (goods, obstruction, tints, lighting) comes from the Milestone 1 SceneRandomizer, unchanged.
Pure standard-library Python, like the Milestone 1 controller, so any Python Webots picks will run it.
"""
import json
import math
import os
import random
import struct
import zlib

from controller import Supervisor

import scene_randomizer as sr

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(os.path.dirname(os.path.dirname(HERE)), "lab_config.json")
ROBOT_Z = 0.0975
CAM_FORWARD = 0.2
HALF_FOV = 0.55
SETTLE_STEPS = 6
PARK = {"cart": [-30.0, 0.0, -5.0], "cue": [-50.0, 0.0, -5.0], "person": [-32.0, 0.0, -5.0], "forklift": [-34.0, 0.0, -5.0]}
UNMAPPED = 255


# ------------------------------------------------------------- PNG and masks (as in Milestone 1)
def _chunk(tag, payload):
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)


def write_png(path, width, height, rows, color_type):
    raw = bytearray()
    for row in rows:
        raw.append(0)
        raw += row
    header = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header) + _chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + _chunk(b"IEND", b""))


def red_table():
    onto = json.load(open(os.path.join(HERE, "semantic_classes.json")))
    table = bytearray([UNMAPPED]) * 256
    for c in onto["classes"]:
        table[c["rgb_8bit"][0]] = c["id"]
    return bytes(table)


def rgb_rows(buffer, w, h):
    buf = bytearray(buffer)
    buf[0::4], buf[2::4] = bytes(buf[2::4]), bytes(buf[0::4])
    del buf[3::4]
    s = 3 * w
    return [bytes(buf[y * s:(y + 1) * s]) for y in range(h)]


def mask_rows(buffer, w, h, table):
    mapped = bytes(buffer[2::4]).translate(table)
    unmapped = mapped.count(UNMAPPED)
    mapped = mapped.replace(bytes([UNMAPPED]), b"\x00")
    return [mapped[y * w:(y + 1) * w] for y in range(h)], unmapped


# ------------------------------------------------------------- geometry
def in_view(rng, cam, yaw, dist):
    b = rng.uniform(-HALF_FOV * 0.7, HALF_FOV * 0.7)
    d = rng.uniform(*dist)
    return cam[0] + d * math.cos(yaw + b), cam[1] + d * math.sin(yaw + b)


def floor_ok(x, y, blocked, half=0.8):
    if not (sr.SAFETY_X[0] <= x <= sr.SAFETY_X[1] and -2.5 <= y <= 2.5):
        return False
    if not (sr.INTERIOR_X[0] + 0.6 < x < sr.INTERIOR_X[1] - 0.6):
        return False
    box = (x - half, x + half, y - half, y + half)
    if any(sr._overlaps(box, r) for r in sr._rack_footprints()):
        return False
    return not any(sr._overlaps(box, b) for b in blocked)


def scene_blockers(params):
    o = params["obstruction"]
    boxes = [(o["x"] - 0.7, o["x"] + 0.7, o["y"] - 0.5, o["y"] + 0.5)]
    boxes += [(g["x"] - 0.75, g["x"] + 0.75, g["y"] - 0.75, g["y"] + 0.75) for g in params["floor_goods"]]
    return boxes


class Lab:
    def __init__(self):
        self.robot = Supervisor()
        self.dt = int(self.robot.getBasicTimeStep())
        self.cam = self.robot.getDevice("camera")
        self.cam.enable(self.dt)
        self.cam.recognitionEnable(self.dt)
        self.cam.enableRecognitionSegmentation()
        self.node = self.robot.getSelf()
        self.motors = [self.robot.getDevice(n) for n in ("left wheel", "right wheel")]
        for m in self.motors:
            m.setPosition(float("inf")); m.setVelocity(0.0)
        self.rand = sr.SceneRandomizer(self.robot, goods_colour=None)
        self.obj = {"cart": self.robot.getFromDef("SAFETY_CART_0"), "cue": self.robot.getFromDef("CUE_DECAL"),
                    "person": self.robot.getFromDef("SAFETY_PERSON_0"), "forklift": self.robot.getFromDef("SAFETY_FORKLIFT_0")}
        self.table = red_table()

    def step(self, n=1):
        for _ in range(n):
            if self.robot.step(self.dt) == -1:
                raise SystemExit(0)

    def put(self, kind, pose):
        n = self.obj[kind]
        if pose is None:
            n.getField("translation").setSFVec3f(list(PARK[kind])); return
        x, y, h = pose
        z = 0.003 if kind == "cue" else 0.0
        n.getField("translation").setSFVec3f([x, y, z])
        n.getField("rotation").setSFRotation([0.0, 0.0, 1.0, h])

    def freeze_robot(self, x, y, yaw):
        """Assert the pose and zero the motion, then render one step. Every variant of a scene starts from this
        identical state, and Webots physics is deterministic, so the camera pose is identical across variants."""
        self.node.getField("translation").setSFVec3f([x, y, ROBOT_Z])
        self.node.getField("rotation").setSFRotation([0.0, 0.0, 1.0, yaw])
        self.node.resetPhysics()
        self.step(1)

    def place_robot(self, x, y, yaw):
        t, r = self.node.getField("translation"), self.node.getField("rotation")
        for settle in (SETTLE_STEPS, 1):
            t.setSFVec3f([x, y, ROBOT_Z]); r.setSFRotation([0.0, 0.0, 1.0, yaw])
            self.node.resetPhysics()
            self.step(settle)

    def capture(self, out, frame, meta, f):
        w, h = self.cam.getWidth(), self.cam.getHeight()
        img = self.cam.getImage()
        seg = self.cam.getRecognitionSegmentationImage()
        pose = self.node.getField("translation").getSFVec3f()
        write_png(os.path.join(out, "rgb", frame + ".png"), w, h, rgb_rows(img, w, h), 2)
        rows, unmapped = mask_rows(seg, w, h, self.table)
        write_png(os.path.join(out, "masks", frame + ".png"), w, h, rows, 0)
        f.write(json.dumps(dict(meta, frame=frame, unmapped=unmapped, robot_pose_read=[round(v, 5) for v in pose])) + "\n")

    def sample(self, seed, mode, p_cart, p_cue, cart_dist=(1.5, 3.6)):
        rng = random.Random(seed * 7919 + 13)
        params = self.rand.sample(seed)
        blocked = scene_blockers(params)
        for _ in range(200):
            x, y, yaw = rng.uniform(-4.2, 1.8), rng.uniform(-0.35, 0.35), rng.uniform(-0.3, 0.3)
            if floor_ok(x, y, blocked, half=0.35) or (-4.6 < x < 2.0 and not any(sr._overlaps((x - .35, x + .35, y - .35, y + .35), b) for b in blocked)):
                break
        cam = (x + CAM_FORWARD * math.cos(yaw), y + CAM_FORWARD * math.sin(yaw))
        robot_box = (x - 0.6, x + 0.6, y - 0.6, y + 0.6)
        taken = blocked + [robot_box]
        plan = {"cart": None, "cue": None, "person": None, "forklift": None}
        cart_on = mode == "test_cf" or rng.random() < p_cart
        if cart_on:
            for _ in range(200):
                cx, cy = in_view(rng, cam, yaw, tuple(cart_dist))
                if floor_ok(cx, cy, taken):
                    plan["cart"] = (cx, cy, rng.uniform(-math.pi, math.pi)); break
        if plan["cart"]:
            taken.append((plan["cart"][0] - 1.0, plan["cart"][0] + 1.0, plan["cart"][1] - 1.0, plan["cart"][1] + 1.0))
        if mode in ("corr", "test_cf"):
            if plan["cart"]:
                plan["cue"] = (plan["cart"][0], plan["cart"][1], plan["cart"][2] + rng.uniform(-0.4, 0.4))
        elif rng.random() < p_cue:
            for _ in range(200):
                dx, dy = in_view(rng, cam, yaw, (1.4, 3.8))
                if floor_ok(dx, dy, taken):
                    plan["cue"] = (dx, dy, rng.uniform(-math.pi, math.pi)); break
        if plan["cue"] and plan["cue"] != plan["cart"]:
            taken.append((plan["cue"][0] - 1.0, plan["cue"][0] + 1.0, plan["cue"][1] - 1.0, plan["cue"][1] + 1.0))
        for kind in ("person", "forklift"):
            if rng.random() < 0.35:
                for _ in range(100):
                    px, py = in_view(rng, cam, yaw, (1.8, 4.5))
                    if floor_ok(px, py, taken, half=0.9):
                        plan[kind] = (px, py, rng.uniform(-math.pi, math.pi))
                        taken.append((px - 1.0, px + 1.0, py - 1.0, py + 1.0)); break
        return params, (x, y, yaw), plan

    def run_job(self, job, out_root):
        out = os.path.join(out_root, job["name"])
        for d in ("rgb", "masks"):
            os.makedirs(os.path.join(out, d), exist_ok=True)
        done = os.path.join(out, "DONE")
        if os.path.exists(done):
            return
        with open(os.path.join(out, "metadata.jsonl"), "w") as f:
            for i in range(job["n"]):
                seed = job["seed_base"] + i
                params, (x, y, yaw), plan = self.sample(seed, job["mode"], job.get("p_cart", 0.75), job.get("p_cue", 0.7),
                                                        job.get("cart_dist", (1.5, 3.6)))
                self.rand.clear()
                self.rand.apply(params)
                for kind, pose in plan.items():
                    self.put(kind, pose)
                self.place_robot(x, y, yaw)
                meta = {"seed": seed, "mode": job["mode"], "robot": [round(x, 4), round(y, 4), round(yaw, 4)],
                        "plan": {k: (None if v is None else [round(a, 4) for a in v]) for k, v in plan.items()}}
                if job["mode"] != "test_cf":
                    self.freeze_robot(x, y, yaw)
                    self.capture(out, "%06d" % i, dict(meta, variant="full"), f)
                    continue
                variants = [("full", {}), ("no_cart", {"cart": None}), ("no_cue", {"cue": None}), ("none", {"cart": None, "cue": None})]
                for name, removed in variants:
                    for kind in ("cart", "cue"):
                        self.put(kind, removed.get(kind, plan[kind]) if kind in removed else plan[kind])
                    self.freeze_robot(x, y, yaw)
                    self.capture(out, "%06d_%s" % (i, name), dict(meta, variant=name), f)
                if i % 200 == 0:
                    print("%s %d/%d" % (job["name"], i, job["n"]), flush=True)
        open(done, "w").write("ok\n")
        print("job done", job["name"], flush=True)


def main():
    cfg = json.load(open(CONFIG))
    lab = Lab()
    lab.step(SETTLE_STEPS)
    for job in cfg["jobs"]:
        lab.run_job(job, cfg["out_root"])
    print("ALL_JOBS_DONE", flush=True)
    lab.robot.simulationQuit(0)


main()
