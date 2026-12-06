"""Scene metadata and ground-truth object graph for synthetic scenes.

A scene is generated deterministically from a seed *derived from the category
and challenge*, so different combinations produce genuinely different layouts
while staying reproducible. Each object records its category, pixel position,
bounding box, and component attributes so the renderer and the question
generator share one source of truth.

Nothing here calls an AI model: the ground truth is procedural by construction.
"""

from __future__ import annotations

import zlib
from dataclasses import asdict, dataclass, field
from typing import Any

IMAGE_SIZE = 768
MIDLINE_Y = IMAGE_SIZE // 2
MIN_HALF_SPREAD_PX = 40  # guarantee a clear majority for the half-count question


COMPONENT_LIBRARY = {
    "robotic_arm": ["base", "shoulder", "upper_arm", "elbow", "forearm", "end_effector"],
    "conveyor_belt": ["frame", "rollers", "belt", "motor", "guide_rail"],
    "industrial_gripper": ["palm", "finger_left", "finger_right", "servo", "wrist_mount"],
    "mechanical_joint": ["housing", "bearing", "shaft", "seal", "fastener"],
    "manufacturing_workstation": ["table", "fixture", "sensor_pod", "tool_rack", "safety_barrier"],
}

DEFECT_TYPES = [
    "surface_scratch",
    "crack",
    "discoloration",
    "misalignment",
]

# The visually distinctive component per category. The "missing_component"
# challenge removes exactly this one from a single object, which is what the
# component-presence question asks about.
DISTINCTIVE_COMPONENT = {
    "robotic_arm": "end_effector",
    "conveyor_belt": "motor",
    "industrial_gripper": "wrist_mount",
    "mechanical_joint": "shaft",
    "manufacturing_workstation": "tool_rack",
}


@dataclass
class SceneObject:
    obj_id: str
    category: str
    x: int
    y: int
    width: int
    height: int
    rotation: float
    components: list[str]
    defect: str | None = None
    occluded: bool = False

    @property
    def bbox(self) -> list[int]:
        return [self.x, self.y, self.x + self.width, self.y + self.height]

    @property
    def center(self) -> list[int]:
        return [self.x + self.width // 2, self.y + self.height // 2]

    @property
    def in_upper_half(self) -> bool:
        return self.center[1] < MIDLINE_Y


@dataclass
class SceneMetadata:
    scene_id: str
    seed: int
    category: str
    challenge: str
    image_path: str = ""
    objects: list[SceneObject] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "seed": self.seed,
            "category": self.category,
            "challenge": self.challenge,
            "image_path": self.image_path,
            "notes": list(self.notes),
            "objects": [asdict(o) for o in self.objects],
        }

    @property
    def object_count(self) -> int:
        return len(self.objects)

    def find_object(self, obj_id: str) -> SceneObject | None:
        return next((o for o in self.objects if o.obj_id == obj_id), None)

    def defective_objects(self) -> list[SceneObject]:
        return [o for o in self.objects if o.defect]

    def occluded_objects(self) -> list[SceneObject]:
        return [o for o in self.objects if o.occluded]

    def upper_half_count(self) -> int:
        return sum(1 for o in self.objects if o.in_upper_half)

    def lower_half_count(self) -> int:
        return self.object_count - self.upper_half_count()

    def horizontal_spread(self) -> int:
        xs = [o.center[0] for o in self.objects]
        return (max(xs) - min(xs)) if xs else 0


def _slug(text: str) -> str:
    return text.strip().lower().replace(" ", "_")


class _Rng:
    """Tiny deterministic PRNG so scene layout never depends on `random`."""

    def __init__(self, seed: int) -> None:
        self._state = seed & 0xFFFFFFFF

    def next(self) -> int:
        self._state = (1103515245 * self._state + 12345) & 0x7FFFFFFF
        return self._state

    def randint(self, lo: int, hi: int) -> int:
        if hi <= lo:
            return lo
        return lo + self.next() % (hi - lo + 1)

    def choice(self, seq):
        return seq[self.next() % len(seq)]


def _y_positions_for_majority(desired_upper: bool, n: int, rng: _Rng) -> list[int]:
    """Pick centre-Y values that guarantee a strict majority in one half."""
    majority = n // 2 + 1
    centres: list[int] = []
    for i in range(n):
        prefer_upper = desired_upper if i < majority else not desired_upper
        if prefer_upper:
            low, high = 90, MIDLINE_Y - MIN_HALF_SPREAD_PX
        else:
            low, high = MIDLINE_Y + MIN_HALF_SPREAD_PX, IMAGE_SIZE - 90
        centres.append(rng.randint(low, high))
    return centres


def generate_scene(
    category: str,
    challenge: str,
    seed: int,
    scene_index: int = 0,
    min_objects: int = 4,
    max_objects: int = 8,
) -> SceneMetadata:
    """Procedurally build a scene description for the given challenge."""
    # Mix the category + challenge into the seed so different combinations do
    # not all collapse onto the same layout.
    combo_seed = seed + zlib.crc32(f"{category}:{challenge}".encode()) + scene_index * 7919
    rng = _Rng(combo_seed)
    scene_id = f"{_slug(category)}_{_slug(challenge)}_{seed}_{scene_index}"

    n_objects = rng.randint(min_objects, max_objects)
    if challenge == "variable_part_count":
        n_objects = rng.randint(max_objects, max_objects + 3)
    if challenge == "multi_object_scene":
        n_objects = max(n_objects, max_objects)

    # Spread objects across columns; rows chosen to satisfy the half question.
    # Use a high bit of the PRNG - the low bit of an LCG alternates and would
    # bias every scene toward the same half.
    desired_upper = ((rng.next() >> 14) & 1) == 1
    # Scene-level spacing regime so the horizontal-spread question varies.
    wide_spacing = ((rng.next() >> 15) & 1) == 1
    cols = 3 if wide_spacing or n_objects > 6 else 2
    y_centres = _y_positions_for_majority(desired_upper, n_objects, rng)
    margin = 60 if wide_spacing else 190
    cell_w = (IMAGE_SIZE - 2 * margin) // max(1, cols - 1 if cols > 1 else 1)

    objects: list[SceneObject] = []
    for i in range(n_objects):
        col = i % max(1, cols)
        w = rng.randint(88, 148)
        h = rng.randint(88, 148)
        cx = margin + col * cell_w + rng.randint(-cell_w // 6, cell_w // 6) if cols > 1 else IMAGE_SIZE // 2
        cy = y_centres[i]
        x = int(min(max(10, cx - w // 2), IMAGE_SIZE - w - 10))
        y = int(min(max(10, cy - h // 2), IMAGE_SIZE - h - 10))

        comps = list(COMPONENT_LIBRARY[category])
        if challenge == "missing_component" and i == 0:
            distinctive = DISTINCTIVE_COMPONENT[category]
            comps = [c for c in comps if c != distinctive]

        defect = None
        if challenge == "simulated_surface_defect" and i in (0, 1):
            defect = rng.choice(DEFECT_TYPES)

        occluded = challenge == "occluded_component" and i == n_objects - 1

        objects.append(
            SceneObject(
                obj_id=f"obj_{i}",
                category=category,
                x=x,
                y=y,
                width=w,
                height=h,
                rotation=float(rng.choice([0, 0, 0, 15, 30, 45])),
                components=comps,
                defect=defect,
                occluded=occluded,
            )
        )

    notes: list[str] = []
    if challenge == "missing_component":
        notes.append("Object obj_0 is intentionally missing its distinctive component.")
    if challenge == "incorrect_placement":
        notes.append("One component is drawn offset from its nominal mounting position.")
    if challenge == "simulated_surface_defect":
        notes.append("Simulated surface defects are drawn onto defective objects.")
    if challenge == "occluded_component":
        notes.append("The final object is partially occluded by a foreground plate.")

    return SceneMetadata(
        scene_id=scene_id,
        seed=seed,
        category=category,
        challenge=challenge,
        objects=objects,
        notes=notes,
    )


def generate_scene_variants(
    category: str,
    challenge: str,
    seed: int,
    count: int = 6,
    min_objects: int = 4,
    max_objects: int = 8,
) -> list[SceneMetadata]:
    """Generate several deterministic variations of the same scene family."""
    return [
        generate_scene(category, challenge, seed, scene_index=i,
                       min_objects=min_objects, max_objects=max_objects)
        for i in range(count)
    ]
