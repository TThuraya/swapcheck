"""Per-episode scene randomisation for the warehouse aisle.

Everything is driven by a single episode seed through a private
`random.Random` instance, so a seed reproduces its scene exactly and nothing
leaks in from global random state.

What varies: how many goods there are and which rack bays hold them, what
type and colour those goods are, where the aisle obstruction sits and how far
it intrudes, the floor and wall tint, the rack colours, the lighting, and the
robot's start pose within a small tolerance.

What stays fixed: the semantic ontology, the camera, the robot, the warehouse
topology (floor, walls, rack positions), the controller behaviour and the
dataset format.

Ranges are deliberately conservative. Geometry is validated before anything
is committed to the scene, and floor-level goods are rejection-sampled
against the racks, the walls, the robot's corridor and each other, so an
episode can never contain an object the robot would drive into or a load
floating in mid-air.

Goods are not created at runtime. Webots rejects importMFNodeFromString for
any node referencing a PROTO -- verified directly: plain base-node Solids
import, PROTO-bearing ones are silently dropped. So the world carries a pool
of pre-instantiated loads and this module repositions them, parking the
unused ones far below the floor where nothing can see them.
"""

import math
import random

# --- Fixed warehouse geometry (must match worlds/warehouse_aisle.wbt) ------
RACK_X = (-2.5, -1.0, 0.5)
RACK_Y = (1.7, -1.7)
RACK_HALF_X = 0.7
RACK_HALF_Y = 0.5
DECK_TOPS = (0.78, 1.53)  # top surface of the lower and upper shelf decks
PALLET_THICKNESS = 0.14

INTERIOR_X = (-4.9, 4.9)
INTERIOR_Y = (-2.9, 2.9)
WALL_MARGIN = 0.35

# The robot drives from the start marker to the goal along y = 0. Nothing on
# the floor may enter this corridor.
CORRIDOR_X = (-4.6, 2.8)
CORRIDOR_HALF_Y = 0.55

ROBOT_HALF_WIDTH = 0.19

# --- Randomisation ranges --------------------------------------------------
GOODS_SLOTS_RANGE = (4, 9)  # of the 12 rack bay/level slots
FLOOR_GOODS_RANGE = (0, 2)  # plus the two special loads (stack, storage box)

# The obstruction's inner edge, i.e. how far it reaches toward the centreline.
# 0.45 m leaves 0.26 m of clearance beside the robot; it can never block the
# aisle outright.
OBSTRUCTION_INNER_EDGE = (0.45, 0.78)
OBSTRUCTION_X = (-2.2, 0.2)

START_X = (-4.05, -3.95)
START_Y = (-0.08, 0.08)
START_YAW = (-0.014, 0.014)  # rad, about +/- 0.8 degrees

LUMINOSITY = (0.65, 1.25)
FILL_INTENSITY = (0.35, 0.95)
FILL_AZIMUTH = (-2.8, -0.4)  # rad
FILL_ELEVATION = (-1.25, -0.55)  # rad, always pointing downward

FLOOR_TINT = (0.72, 1.0)
WALL_TINT = (0.78, 1.0)

RACK_FRAME_COLOURS = (
    (0.85, 0.35, 0.05),
    (0.78, 0.42, 0.08),
    (0.20, 0.34, 0.62),
    (0.62, 0.16, 0.14),
    (0.90, 0.62, 0.06),
)
RACK_DECK_COLOURS = (
    (0.30, 0.36, 0.45),
    (0.24, 0.28, 0.33),
    (0.38, 0.40, 0.43),
)
# Pool layout, mirroring worlds/warehouse_aisle.wbt.
POOL_KINDS = ["cardboard"] * 6 + ["wooden"] * 4 + ["crate"] * 4
POOL_SIZE = len(POOL_KINDS)
PARK_Z = -5.0  # well below the floor; parked loads are never visible

# --- safety-critical objects (classes 4, 5, 6) -----------------------------
# Presence probabilities, tuned so the 20-episode set contains fully static
# scenes, single-class scenes and all-three scenes.
# Cart presence was raised from 0.65 after the Task 10 statistics showed it
# was the rarest class by a wide margin (0.92% of pixels).
P_CART = 0.88
P_PERSON = 0.82
P_FORKLIFT = 0.72

# Bounded, realistic speeds. A walking worker is faster than a manoeuvring
# forklift; the cart only ever creeps.
PERSON_SPEED = (0.55, 1.10)      # m/s
FORKLIFT_SPEED = (0.35, 0.80)    # m/s
CART_SPEED = (0.10, 0.25)        # m/s
MAX_OBJECT_SPEED = 1.30          # m/s, hard ceiling the validator enforces

# The whole cross-aisle east of the racks, plus the aisle itself, is fair
# game. Objects stay inside this and never enter a rack footprint.
SAFETY_X = (-2.6, 4.4)
SAFETY_Y = (-2.4, 2.4)

# The robot drives the aisle on a known schedule, so a solid object is only
# allowed near its path when the robot is far away. The pedestrian has no
# bounding object and cannot actually collide, but is held clear anyway so it
# never visibly clips through the robot.
ROBOT_SPEED = 0.2925             # m/s
ROBOT_DRIVE_TIME = 20.51         # s before it stops at the destination
CLEARANCE = {"cart": 1.10, "person": 0.95, "forklift": 1.60}

CRATE_COLOURS = (
    (0.90, 0.20, 0.20),
    (0.15, 0.40, 0.75),
    (0.20, 0.60, 0.30),
    (0.85, 0.65, 0.10),
    (0.45, 0.25, 0.60),
)


def _overlaps(a, b, margin=0.0):
    """Axis-aligned overlap test on (x0, x1, y0, y1) footprints."""
    return not (
        a[1] + margin <= b[0]
        or a[0] - margin >= b[1]
        or a[3] + margin <= b[2]
        or a[2] - margin >= b[3]
    )


def _rack_footprints():
    boxes = []
    for x in RACK_X:
        for y in RACK_Y:
            boxes.append((x - RACK_HALF_X, x + RACK_HALF_X,
                          y - RACK_HALF_Y, y + RACK_HALF_Y))
    return boxes


class SceneRandomizer:
    """Samples one episode's scene and applies it through the supervisor."""

    def __init__(self, supervisor, goods_colour, episode_duration=23.8,
                 profile=None):
        self.supervisor = supervisor
        self.goods_colour = goods_colour
        self.episode_duration = episode_duration
        # A profile shifts the sampling ranges without changing the ontology
        # or the scene topology. The test split uses a harder one.
        profile = profile or {}
        self.p_cart = profile.get("p_cart", P_CART)
        self.p_person = profile.get("p_person", P_PERSON)
        self.p_forklift = profile.get("p_forklift", P_FORKLIFT)
        self.motion_bias = profile.get("motion_bias", 0.0)
        self.goods_slots = tuple(profile.get("goods_slots",
                                             GOODS_SLOTS_RANGE))
        self.luminosity = tuple(profile.get("luminosity", LUMINOSITY))
        self.obstruction_inner_edge = tuple(
            profile.get("obstruction_inner_edge", OBSTRUCTION_INNER_EDGE)
        )
        self.profile_name = profile.get("name", "standard")
        self.pool = []
        for index in range(POOL_SIZE):
            node = supervisor.getFromDef("POOL_%02d" % index)
            box = supervisor.getFromDef("POOL_%02d_BOX" % index)
            if node is None:
                raise RuntimeError(
                    "goods pool member POOL_%02d is missing from the world"
                    % index
                )
            self.pool.append({"node": node, "box": box,
                              "kind": POOL_KINDS[index]})
        self.specials = {
            "stack": supervisor.getFromDef("POOL_STACK"),
            "storage_box": supervisor.getFromDef("POOL_STORAGE"),
        }
        self.safety = {
            "cart": supervisor.getFromDef("SAFETY_CART_0"),
            "person": supervisor.getFromDef("SAFETY_PERSON_0"),
            "forklift": supervisor.getFromDef("SAFETY_FORKLIFT_0"),
        }
        self.safety_parked = {
            "cart": [-30.0, 0.0, PARK_Z],
            "person": [-32.0, 0.0, PARK_Z],
            "forklift": [-34.0, 0.0, PARK_Z],
        }

    # -- lifecycle ---------------------------------------------------------
    def clear(self):
        """Park every pool member below the floor.

        Called before each episode, so nothing a previous episode placed can
        still be standing when the next one starts.
        """
        for index, member in enumerate(self.pool):
            self._park(member["node"], index)
        for offset, node in enumerate(self.specials.values()):
            if node is not None:
                self._park(node, POOL_SIZE + offset)
        # Safety objects go back below the floor; the episode puts back only
        # the ones it actually enables.
        for kind, node in self.safety.items():
            if node is not None:
                node.getField("translation").setSFVec3f(
                    list(self.safety_parked[kind])
                )
                node.getField("rotation").setSFRotation([0.0, 0.0, 1.0, 0.0])

    def _park(self, node, index):
        node.getField("translation").setSFVec3f(
            [-20.0 - index, 0.0, PARK_Z]
        )
        node.getField("rotation").setSFRotation([0.0, 0.0, 1.0, 0.0])

    # -- sampling ----------------------------------------------------------
    def sample(self, seed):
        """Draw one episode's parameters. Pure: touches no scene state."""
        rng = random.Random(seed)

        slots = [(x, y, z) for x in RACK_X for y in RACK_Y for z in DECK_TOPS]
        rng.shuffle(slots)
        slot_count = rng.randint(*self.goods_slots)
        chosen = sorted(slots[:slot_count])

        rack_goods = []
        for slot_index, (x, y, deck) in enumerate(chosen):
            # The load's type is whatever the pool member at this position
            # is, so the recorded parameters describe the real scene.
            kind = POOL_KINDS[slot_index % POOL_SIZE]
            rack_goods.append({
                "x": round(x + rng.uniform(-0.12, 0.12), 4),
                "y": round(y + rng.uniform(-0.08, 0.08), 4),
                "deck_top": deck,
                "kind": kind,
                "size": round(rng.uniform(0.45, 0.62), 3),
                "crate_colour": list(rng.choice(CRATE_COLOURS)),
                "rotation": round(rng.uniform(-0.25, 0.25), 4),
            })

        # Obstruction: side, position along the aisle, and how far in.
        side = rng.choice((1.0, -1.0))
        inner_edge = rng.uniform(*self.obstruction_inner_edge)
        obstruction = {
            "x": round(rng.uniform(*OBSTRUCTION_X), 4),
            "side": "left" if side > 0 else "right",
            "inner_edge": round(inner_edge, 4),
            "y": round(side * (inner_edge + 0.4), 4),
            "clearance": round(inner_edge - ROBOT_HALF_WIDTH, 4),
            "kind": POOL_KINDS[len(rack_goods) % POOL_SIZE],
            "crate_colour": list(rng.choice(CRATE_COLOURS)),
        }

        floor_goods = self._sample_floor_goods(rng, obstruction)

        start_pose = {
            "x": round(rng.uniform(*START_X), 4),
            "y": round(rng.uniform(*START_Y), 4),
            "yaw": round(rng.uniform(*START_YAW), 5),
        }

        safety_objects = self.sample_safety(rng, start_pose,
                                            self.episode_duration)

        floor_tint = round(rng.uniform(*FLOOR_TINT), 4)
        wall_tint = round(rng.uniform(*WALL_TINT), 4)
        azimuth = rng.uniform(*FILL_AZIMUTH)
        elevation = rng.uniform(*FILL_ELEVATION)

        return {
            "seed": seed,
            "profile": self.profile_name,
            "goods_count": len(rack_goods) + len(floor_goods) + 1,
            "rack_goods_count": len(rack_goods),
            "floor_goods_count": len(floor_goods),
            "rack_goods": rack_goods,
            "floor_goods": floor_goods,
            "obstruction": obstruction,
            "start_pose": start_pose,
            "safety_objects": safety_objects,
            "safety_present": sorted(
                k for k, v in safety_objects.items() if v.get("present")
            ),
            "safety_moving": sorted(
                k for k, v in safety_objects.items()
                if v.get("present") and v.get("motion") not in ("static",
                                                                "parked")
            ),
            "lighting": {
                "background_luminosity": round(rng.uniform(*self.luminosity), 4),
                "fill_intensity": round(rng.uniform(*FILL_INTENSITY), 4),
                "fill_azimuth": round(azimuth, 4),
                "fill_elevation": round(elevation, 4),
                "fill_colour": [round(rng.uniform(0.92, 1.0), 3),
                                round(rng.uniform(0.92, 1.0), 3),
                                round(rng.uniform(0.88, 1.0), 3)],
            },
            "appearance": {
                "floor_tint": [floor_tint, floor_tint,
                               round(floor_tint * rng.uniform(0.96, 1.0), 4)],
                "wall_tint": [wall_tint,
                              round(wall_tint * rng.uniform(0.97, 1.0), 4),
                              round(wall_tint * rng.uniform(0.95, 1.0), 4)],
                "rack_frame_colour": list(rng.choice(RACK_FRAME_COLOURS)),
                "rack_deck_colour": list(rng.choice(RACK_DECK_COLOURS)),
            },
        }

    # -- safety-critical objects -------------------------------------------
    def _robot_position(self, t, start_pose):
        """Where the robot is at time t, from its fixed open-loop route."""
        return (start_pose["x"] + ROBOT_SPEED * min(t, ROBOT_DRIVE_TIME),
                start_pose["y"])

    def _path_position(self, spec, t):
        """Position and motion state of one safety object at time t."""
        if spec["motion"] == "static":
            return spec["start"][0], spec["start"][1], "static", 0.0
        t0, t1 = spec["t_start"], spec["t_end"]
        if t <= t0:
            u, state = 0.0, "waiting"
        elif t >= t1:
            u, state = 1.0, "arrived"
        else:
            u, state = (t - t0) / (t1 - t0), "moving"
        x = spec["start"][0] + u * (spec["end"][0] - spec["start"][0])
        y = spec["start"][1] + u * (spec["end"][1] - spec["start"][1])
        speed = spec["speed"] if state == "moving" else 0.0
        return x, y, state, speed

    def _path_clear_of_robot(self, spec, start_pose, duration, kind):
        """True if this object never comes near the robot during the episode."""
        limit = CLEARANCE[kind]
        steps = int(duration / 0.1) + 1
        for i in range(steps):
            t = i * 0.1
            ox, oy, _, _ = self._path_position(spec, t)
            rx, ry = self._robot_position(t, start_pose)
            if math.hypot(ox - rx, oy - ry) < limit:
                return False
        return True

    def _inside_bounds(self, x, y):
        return (SAFETY_X[0] <= x <= SAFETY_X[1]
                and SAFETY_Y[0] <= y <= SAFETY_Y[1])

    def _clear_of_racks(self, x, y, half=0.6):
        box = (x - half, x + half, y - half, y + half)
        return not any(_overlaps(box, r) for r in _rack_footprints())

    def _sample_one_safety(self, rng, kind, motions, speed_range, start_pose,
                           duration):
        """Draw a placement and motion for one object, rejecting bad ones."""
        for _ in range(120):
            motion = rng.choice(motions)
            if motion == "static":
                x = rng.uniform(2.5, 4.2)
                y = rng.uniform(-1.6, 1.6)
                spec = {"motion": "static", "start": (round(x, 4), round(y, 4)),
                        "end": (round(x, 4), round(y, 4)), "speed": 0.0,
                        "t_start": 0.0, "t_end": 0.0,
                        "heading": round(rng.uniform(-3.14, 3.14), 4)}
            else:
                speed = rng.uniform(*speed_range)
                if motion == "cross_aisle":
                    x = rng.uniform(-2.0, 3.6)
                    side = rng.choice((1.0, -1.0))
                    y0, y1 = side * rng.uniform(1.6, 2.3), -side * rng.uniform(1.6, 2.3)
                    start, end = (x, y0), (x, y1)
                else:  # along_aisle
                    # Aisle-length traffic can only stay clear of the robot by
                    # travelling the same way and outrunning it: it starts
                    # ahead of the robot and leaves faster than the robot
                    # follows. Head-on runs are impossible without the two
                    # meeting, and were rejected by the clearance check.
                    y = rng.uniform(-0.9, 0.9)
                    speed = max(speed, ROBOT_SPEED * 1.6)
                    start, end = (rng.uniform(-2.4, -1.6), y), (3.9, y)
                distance = math.hypot(end[0] - start[0], end[1] - start[1])
                travel = distance / speed
                if travel > duration * 0.95:
                    continue
                latest = max(0.1, duration - travel - 0.5)
                t0 = rng.uniform(0.0, min(latest, 2.0) if motion == "along_aisle"
                                 else latest)
                spec = {
                    "motion": motion,
                    "start": (round(start[0], 4), round(start[1], 4)),
                    "end": (round(end[0], 4), round(end[1], 4)),
                    "speed": round(speed, 4),
                    "t_start": round(t0, 3),
                    "t_end": round(t0 + travel, 3),
                    "heading": round(math.atan2(end[1] - start[1],
                                                end[0] - start[0]), 4),
                }

            samples = [self._path_position(spec, i * 0.25)
                       for i in range(int(duration / 0.25) + 1)]
            if not all(self._inside_bounds(px, py) for px, py, _, _ in samples):
                continue
            if not all(self._clear_of_racks(px, py) for px, py, _, _ in samples):
                continue
            if not self._path_clear_of_robot(spec, start_pose, duration, kind):
                continue
            return spec
        return None

    def sample_safety(self, rng, start_pose, duration):
        """Presence, placement and motion for the three safety classes."""
        plan = {}
        wanted = [
            ("cart", "cart_pallet_jack", 4, self.p_cart,
             ("static", "along_aisle"), CART_SPEED),
            ("person", "person", 5, self.p_person,
             ("static", "cross_aisle", "cross_aisle", "along_aisle"),
             PERSON_SPEED),
            ("forklift", "forklift_mobile_vehicle", 6, self.p_forklift,
             ("static", "cross_aisle", "along_aisle"), FORKLIFT_SPEED),
        ]
        for kind, class_name, class_id, probability, motions, speeds in wanted:
            if rng.random() > probability:
                plan[kind] = {"present": False, "class_id": class_id,
                              "class_name": class_name, "motion": "parked",
                              "object_id": "%s_01" % kind}
                continue
            if self.motion_bias:
                motions = tuple(m for m in motions if m != "static") or motions
                if rng.random() > self.motion_bias:
                    motions = motions + ("static",)
            spec = self._sample_one_safety(rng, kind, motions, speeds,
                                           start_pose, duration)
            if spec is None:
                plan[kind] = {"present": False, "class_id": class_id,
                              "class_name": class_name, "motion": "parked",
                              "object_id": "%s_01" % kind,
                              "note": "no valid placement found for this seed"}
                continue
            spec.update({"present": True, "class_id": class_id,
                         "class_name": class_name,
                         "object_id": "%s_01" % kind})
            plan[kind] = spec
        return plan

    def state_at(self, params, t):
        """Per-frame dynamic-object records for the metadata."""
        records = []
        for kind in ("cart", "person", "forklift"):
            spec = params["safety_objects"].get(kind)
            if spec is None or not spec.get("present"):
                continue
            x, y, state, speed = self._path_position(spec, t)
            records.append({
                "object_id": spec["object_id"],
                "class_id": spec["class_id"],
                "class_name": spec["class_name"],
                "motion": spec["motion"],
                "state": state,
                "position": {"x": round(x, 5), "y": round(y, 5)},
                "heading": spec["heading"],
                "velocity": round(speed, 5),
            })
        return records

    def update_safety(self, params, t):
        """Write the safety objects' poses for time t."""
        for kind in ("cart", "person", "forklift"):
            spec = params["safety_objects"].get(kind)
            node = self.safety.get(kind)
            if node is None:
                continue
            if spec is None or not spec.get("present"):
                continue
            x, y, _, _ = self._path_position(spec, t)
            node.getField("translation").setSFVec3f([x, y, 0.0])
            node.getField("rotation").setSFRotation(
                [0.0, 0.0, 1.0, spec["heading"]]
            )

    def _sample_floor_goods(self, rng, obstruction):
        """Rejection-sample floor-level loads that clear everything else."""
        racks = _rack_footprints()
        obstruction_box = (obstruction["x"] - 0.7, obstruction["x"] + 0.7,
                           min(obstruction["y"] - 0.5, obstruction["y"] + 0.5),
                           max(obstruction["y"] - 0.5, obstruction["y"] + 0.5))
        placed, boxes = [], [obstruction_box]

        wanted = rng.randint(*FLOOR_GOODS_RANGE)
        attempts = 0
        while len(placed) < wanted and attempts < 200:
            attempts += 1
            x = rng.uniform(INTERIOR_X[0] + WALL_MARGIN,
                            INTERIOR_X[1] - WALL_MARGIN)
            y = rng.uniform(INTERIOR_Y[0] + WALL_MARGIN,
                            INTERIOR_Y[1] - WALL_MARGIN)
            half = 0.75
            candidate = (x - half, x + half, y - half, y + half)

            # Never inside the robot's corridor.
            if (_overlaps(candidate,
                          (CORRIDOR_X[0], CORRIDOR_X[1],
                           -CORRIDOR_HALF_Y, CORRIDOR_HALF_Y))):
                continue
            if any(_overlaps(candidate, r, 0.05) for r in racks):
                continue
            if any(_overlaps(candidate, b, 0.05) for b in boxes):
                continue

            boxes.append(candidate)
            placed.append({
                "x": round(x, 4),
                "y": round(y, 4),
                "kind": rng.choice(("stack", "storage_box")),
                "pallets": rng.randint(2, 5),
                "crate_colour": list(rng.choice(CRATE_COLOURS)),
                "rotation": round(rng.uniform(-3.14, 3.14), 4),
            })
        return placed

    # -- validation --------------------------------------------------------
    def validate(self, params):
        """Return a list of geometry problems. Empty means the scene is sound."""
        problems = []
        racks = _rack_footprints()

        clearance = params["obstruction"]["clearance"]
        if clearance <= 0.15:
            problems.append("obstruction leaves only %.3f m beside the robot"
                            % clearance)

        start = params["start_pose"]
        start_box = (start["x"] - 0.3, start["x"] + 0.3,
                     start["y"] - 0.3, start["y"] + 0.3)
        if any(_overlaps(start_box, r) for r in racks):
            problems.append("robot start overlaps a rack")
        if not (INTERIOR_X[0] < start["x"] < INTERIOR_X[1]
                and INTERIOR_Y[0] < start["y"] < INTERIOR_Y[1]):
            problems.append("robot start outside the warehouse")

        for good in params["floor_goods"]:
            box = (good["x"] - 0.75, good["x"] + 0.75,
                   good["y"] - 0.75, good["y"] + 0.75)
            if any(_overlaps(box, r) for r in racks):
                problems.append("floor load at (%.2f, %.2f) overlaps a rack"
                                % (good["x"], good["y"]))
            if _overlaps(box, (CORRIDOR_X[0], CORRIDOR_X[1],
                               -CORRIDOR_HALF_Y, CORRIDOR_HALF_Y)):
                problems.append("floor load at (%.2f, %.2f) blocks the aisle"
                                % (good["x"], good["y"]))
            if not (INTERIOR_X[0] < good["x"] < INTERIOR_X[1]
                    and INTERIOR_Y[0] < good["y"] < INTERIOR_Y[1]):
                problems.append("floor load outside the warehouse")

        for good in params["rack_goods"]:
            # A load must sit on a deck, never in mid-air.
            if good["deck_top"] not in DECK_TOPS:
                problems.append("rack load is not on a shelf deck")
            if abs(good["y"]) < 1.2 - RACK_HALF_Y:
                problems.append("rack load has drifted out of its bay")

        return problems

    # -- application -------------------------------------------------------
    def _place(self, member, x, y, base_z, size, colour, rotation):
        """Stand one pool load on a surface at `base_z`."""
        member["node"].getField("translation").setSFVec3f(
            [float(x), float(y), float(base_z)]
        )
        member["node"].getField("rotation").setSFRotation(
            [0.0, 0.0, 1.0, float(rotation)]
        )
        box = member["box"]
        if box is None:
            return
        if member["kind"] == "crate":
            # PlasticCrate's origin is at its base.
            box.getField("size").setSFVec3f([size, size, size * 0.8])
            box.getField("translation").setSFVec3f(
                [0.0, 0.0, PALLET_THICKNESS]
            )
            box.getField("color").setSFColor([float(c) for c in colour])
        else:
            # CardboardBox and WoodenBox are centred on their origin.
            box.getField("size").setSFVec3f([size, size, size])
            box.getField("translation").setSFVec3f(
                [0.0, 0.0, PALLET_THICKNESS + size / 2.0]
            )

    def apply(self, params):
        """Build the sampled scene. `clear()` must have run first."""
        cursor = 0
        for good in params["rack_goods"]:
            self._place(self.pool[cursor], good["x"], good["y"],
                        good["deck_top"], good["size"],
                        good["crate_colour"], good["rotation"])
            good["pool_index"] = cursor
            cursor += 1

        obstruction = params["obstruction"]
        self._place(self.pool[cursor], obstruction["x"], obstruction["y"],
                    0.0, 0.58, obstruction["crate_colour"], 0.0)
        obstruction["pool_index"] = cursor
        cursor += 1

        for good in params["floor_goods"]:
            node = self.specials.get(good["kind"])
            if node is not None:
                node.getField("translation").setSFVec3f(
                    [float(good["x"]), float(good["y"]), 0.0]
                )
                node.getField("rotation").setSFRotation(
                    [0.0, 0.0, 1.0, float(good["rotation"])]
                )
                good["pool_index"] = good["kind"]
            else:
                self._place(self.pool[cursor], good["x"], good["y"], 0.0,
                            0.55, good["crate_colour"], good["rotation"])
                good["pool_index"] = cursor
                cursor += 1

        self._apply_appearance(params)
        self._apply_lighting(params)

    def _set_colour(self, def_name, field, value):
        node = self.supervisor.getFromDef(def_name)
        if node is None:
            return False
        handle = node.getField(field)
        if handle is None:
            return False
        handle.setSFColor([float(v) for v in value])
        return True

    def _apply_appearance(self, params):
        appearance = params["appearance"]
        self._set_colour("FLOOR_APPEARANCE", "colorOverride",
                         appearance["floor_tint"])
        self._set_colour("WALL_APPEARANCE", "colorOverride",
                         appearance["wall_tint"])
        for rack in ("RACK_L1", "RACK_L2", "RACK_L3",
                     "RACK_R1", "RACK_R2", "RACK_R3"):
            self._set_colour(rack, "frameColor",
                             appearance["rack_frame_colour"])
            self._set_colour(rack, "deckColor",
                             appearance["rack_deck_colour"])

    def _apply_lighting(self, params):
        import math

        lighting = params["lighting"]
        background = self.supervisor.getFromDef("BACKGROUND_LIGHT")
        if background is not None:
            handle = background.getField("luminosity")
            if handle is not None:
                handle.setSFFloat(lighting["background_luminosity"])

        fill = self.supervisor.getFromDef("FILL_LIGHT")
        if fill is None:
            return
        azimuth = lighting["fill_azimuth"]
        elevation = lighting["fill_elevation"]
        direction = [
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ]
        fill.getField("direction").setSFVec3f(
            [round(v, 5) for v in direction]
        )
        fill.getField("intensity").setSFFloat(lighting["fill_intensity"])
        fill.getField("color").setSFColor(
            [float(v) for v in lighting["fill_colour"]]
        )
