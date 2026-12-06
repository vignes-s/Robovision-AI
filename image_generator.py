"""Procedural synthetic image generator.

Renders a SceneMetadata description into a PNG using Pillow. Because every
pixel is produced by our own drawing code, the object positions, counts and
defects in the metadata are guaranteed to match the picture. This is what
makes the ground truth trustworthy: it is *drawn*, not inferred.

Also emits a per-object instance mask so validation can independently
re-count the objects from pixels rather than trusting the metadata.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from config import IMAGE_DIR, MASK_DIR
from modules.scene_metadata import SceneMetadata, SceneObject, IMAGE_SIZE

PALETTES = {
    "robotic_arm": [(90, 170, 220), (55, 120, 180), (140, 200, 240)],
    "conveyor_belt": [(120, 130, 145), (80, 92, 110), (160, 172, 186)],
    "industrial_gripper": [(80, 200, 190), (45, 150, 145), (150, 235, 225)],
    "mechanical_joint": [(210, 160, 80), (170, 120, 55), (240, 200, 130)],
    "manufacturing_workstation": [(150, 150, 165), (105, 108, 125), (200, 205, 220)],
}


# --------------------------------------------------------------------------
# background
# --------------------------------------------------------------------------
def _background(size: int, rng: random.Random) -> Image.Image:
    """Dark industrial floor with a soft cyan grid and vignette."""
    y = np.linspace(0.0, 1.0, size, dtype=np.float32)
    x = np.linspace(0.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    base = 14.0 + 16.0 * yy + 6.0 * np.sin(xx * 3.1)
    arr = np.stack([base * 0.75, base * 0.95, base * 1.25], axis=-1)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    grid = Image.new("RGB", (size, size), (0, 0, 0))
    gd = ImageDraw.Draw(grid)
    step = 64
    for i in range(0, size, step):
        shade = 26 + (i // step) % 3 * 3
        gd.line([(i, 0), (i, size)], fill=(shade // 2, shade, shade + 6), width=1)
        gd.line([(0, i), (size, i)], fill=(shade // 2, shade, shade + 6), width=1)
    img = Image.blend(img, grid, 0.35)

    noise = np.random.default_rng(rng.randint(0, 10**6)).normal(0, 4, (size, size, 1))
    arr = np.clip(np.asarray(img, dtype=np.float32) + noise, 0, 255)
    img = Image.fromarray(arr.astype(np.uint8), mode="RGB")

    # radial vignette: darken toward the corners
    cx, cy = size / 2.0, size / 2.0
    radius = math.hypot(cx, cy)
    dist = np.hypot(xx * size - cx, yy * size - cy) / radius
    falloff = np.clip(1.0 - 0.55 * dist**2.2, 0.0, 1.0)[..., None]
    arr = np.asarray(img, dtype=np.float32) * falloff
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _inspection_frame(draw: ImageDraw.ImageDraw, size: int) -> None:
    draw.rectangle([18, 18, size - 19, size - 19], outline=(40, 120, 150), width=2)
    for cx, cy in ((18, 18), (size - 19, 18), (18, size - 19), (size - 19, size - 19)):
        draw.line([(cx - 12, cy), (cx + 12, cy)], fill=(70, 200, 235), width=3)
        draw.line([(cx, cy - 12), (cx, cy + 12)], fill=(70, 200, 235), width=3)


# --------------------------------------------------------------------------
# object drawing (local coordinates 0..w / 0..h)
# --------------------------------------------------------------------------
def _shade(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return tuple(max(0, min(255, int(c * factor))) for c in color)  # type: ignore[return-value]


def _draw_robotic_arm(d: ImageDraw.ImageDraw, w: int, h: int, pal, rng: random.Random, obj: SceneObject) -> None:
    light, mid, hi = pal
    bw = int(w * 0.46)
    d.rounded_rectangle([w * 0.5 - bw / 2, h * 0.72, w * 0.5 + bw / 2, h * 0.92], radius=8, fill=mid, outline=hi)
    d.line([(w * 0.5, h * 0.72), (w * 0.55, h * 0.5)], fill=light, width=max(8, int(w * 0.13)))
    d.line([(w * 0.55, h * 0.5), (w * 0.30, h * 0.30)], fill=light, width=max(7, int(w * 0.11)))
    d.line([(w * 0.30, h * 0.30), (w * 0.62, h * 0.16)], fill=mid, width=max(6, int(w * 0.09)))
    for cx, cy, r in ((w * 0.55, h * 0.5, 0.09), (w * 0.30, h * 0.30, 0.07), (w * 0.62, h * 0.16, 0.05)):
        rr = max(4, int(w * r))
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=hi, outline=_shade(mid, 0.7))
    # end effector claw (the distal component that may be missing)
    if "end_effector" in obj.components:
        ex, ey = w * 0.62, h * 0.16
        d.polygon([(ex, ey), (ex + w * 0.10, ey - h * 0.07), (ex + w * 0.14, ey + h * 0.01)], fill=hi)
        d.line([(ex + w * 0.02, ey - h * 0.02), (ex + w * 0.13, ey - h * 0.02)], fill=mid, width=4)


def _draw_conveyor_belt(d: ImageDraw.ImageDraw, w: int, h: int, pal, rng: random.Random, obj: SceneObject) -> None:
    light, mid, hi = pal
    d.rounded_rectangle([w * 0.04, h * 0.40, w * 0.96, h * 0.74], radius=6, fill=mid, outline=hi, width=2)
    d.rectangle([w * 0.08, h * 0.46, w * 0.92, h * 0.66], fill=_shade(light, 0.55))
    for i in range(5):
        cx = w * (0.14 + i * 0.18)
        rr = h * 0.055
        d.ellipse([cx - rr, h * 0.56 - rr, cx + rr, h * 0.56 + rr], fill=hi, outline=_shade(mid, 0.6))
    if "motor" in obj.components:
        d.rounded_rectangle([w * 0.74, h * 0.76, w * 0.94, h * 0.92], radius=5, fill=light)
    if "guide_rail" in obj.components:
        d.line([(w * 0.04, h * 0.36), (w * 0.96, h * 0.36)], fill=hi, width=4)


def _draw_industrial_gripper(d: ImageDraw.ImageDraw, w: int, h: int, pal, rng: random.Random, obj: SceneObject) -> None:
    light, mid, hi = pal
    d.rounded_rectangle([w * 0.28, h * 0.14, w * 0.72, h * 0.38], radius=6, fill=mid, outline=hi, width=2)
    if "wrist_mount" in obj.components:
        d.rounded_rectangle([w * 0.40, h * 0.05, w * 0.60, h * 0.16], radius=4, fill=hi)
    for side in (-1, 1):
        fx = w * 0.5 + side * w * 0.16
        d.line([(fx, h * 0.36), (fx + side * w * 0.05, h * 0.86)], fill=light, width=max(6, int(w * 0.07)))
        d.line([(fx + side * w * 0.05, h * 0.80), (fx - side * w * 0.03, h * 0.80)], fill=hi, width=4)
    if "servo" in obj.components:
        d.ellipse([w * 0.42, h * 0.42, w * 0.58, h * 0.58], fill=hi, outline=_shade(mid, 0.7))


def _draw_mechanical_joint(d: ImageDraw.ImageDraw, w: int, h: int, pal, rng: random.Random, obj: SceneObject) -> None:
    light, mid, hi = pal
    cx, cy = w * 0.5, h * 0.42
    r = min(w, h) * 0.30
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=mid, outline=hi, width=3)
    d.ellipse([cx - r * 0.55, cy - r * 0.55, cx + r * 0.55, cy + r * 0.55], fill=_shade(light, 0.5))
    d.ellipse([cx - r * 0.22, cy - r * 0.22, cx + r * 0.22, cy + r * 0.22], fill=hi)
    if "shaft" in obj.components:
        d.line([(cx, cy + r), (cx, h * 0.92)], fill=light, width=max(6, int(w * 0.08)))
    if "fastener" in obj.components:
        for ang in range(0, 360, 45):
            px = cx + math.cos(math.radians(ang)) * r * 0.78
            py = cy + math.sin(math.radians(ang)) * r * 0.78
            d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=_shade(mid, 1.4))


def _draw_workstation(d: ImageDraw.ImageDraw, w: int, h: int, pal, rng: random.Random, obj: SceneObject) -> None:
    light, mid, hi = pal
    d.rectangle([w * 0.06, h * 0.62, w * 0.94, h * 0.72], fill=mid, outline=hi, width=2)
    for lx in (0.14, 0.86):
        d.line([(w * lx, h * 0.72), (w * lx, h * 0.94)], fill=_shade(mid, 0.8), width=6)
    if "fixture" in obj.components:
        d.rounded_rectangle([w * 0.30, h * 0.44, w * 0.56, h * 0.62], radius=4, fill=light)
    if "sensor_pod" in obj.components:
        d.rounded_rectangle([w * 0.62, h * 0.34, w * 0.76, h * 0.50], radius=4, fill=hi)
        d.ellipse([w * 0.65, h * 0.37, w * 0.73, h * 0.45], fill=(235, 90, 90))
    if "tool_rack" in obj.components:
        d.line([(w * 0.06, h * 0.30), (w * 0.06, h * 0.62)], fill=light, width=5)
        d.line([(w * 0.06, h * 0.32), (w * 0.20, h * 0.32)], fill=light, width=4)
    if "safety_barrier" in obj.components:
        d.line([(w * 0.90, h * 0.30), (w * 0.90, h * 0.62)], fill=(230, 190, 70), width=5)


_DRAWERS = {
    "robotic_arm": _draw_robotic_arm,
    "conveyor_belt": _draw_conveyor_belt,
    "industrial_gripper": _draw_industrial_gripper,
    "mechanical_joint": _draw_mechanical_joint,
    "manufacturing_workstation": _draw_workstation,
}


def _apply_defect(patch: Image.Image, defect: str, rng: random.Random) -> None:
    w, h = patch.size
    layer = Image.new("RGBA", patch.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    if defect == "surface_scratch":
        for _ in range(3):
            x0, y0 = rng.randint(0, w // 2), rng.randint(0, h)
            x1, y1 = x0 + rng.randint(w // 5, w // 2), y0 + rng.randint(-h // 6, h // 6)
            d.line([(x0, y0), (x1, y1)], fill=(255, 245, 210, 220), width=2)
    elif defect == "crack":
        pts = [(w * 0.3, h * 0.15)]
        x, y = w * 0.3, h * 0.15
        while y < h * 0.85:
            x += rng.randint(-12, 12)
            y += rng.randint(14, 26)
            pts.append((x, y))
        d.line(pts, fill=(250, 240, 220, 235), width=2)
    elif defect == "discoloration":
        cx, cy = w * 0.5, h * 0.5
        r = min(w, h) * 0.22
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(190, 70, 60, 140))
    elif defect == "misalignment":
        cx, cy = w * 0.68, h * 0.34
        d.rectangle([cx - w * 0.10, cy - h * 0.06, cx + w * 0.10, cy + h * 0.06],
                    outline=(255, 120, 90, 220), width=2)
    patch.alpha_composite(layer)


def _render_object(obj: SceneObject, rng: random.Random) -> Image.Image:
    pal = PALETTES[obj.category]
    patch = Image.new("RGBA", (obj.width, obj.height), (0, 0, 0, 0))
    d = ImageDraw.Draw(patch)
    _DRAWERS[obj.category](d, obj.width, obj.height, pal, rng, obj)
    if obj.defect:
        _apply_defect(patch, obj.defect, rng)
    if obj.rotation:
        patch = patch.rotate(obj.rotation, resample=Image.BICUBIC, expand=False)
    return patch


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def render_scene(scene: SceneMetadata, out_dir: Path | None = None, mask_dir: Path | None = None) -> SceneMetadata:
    """Render `scene` to disk and stamp the resulting paths onto the metadata."""
    out_dir = out_dir or IMAGE_DIR
    mask_dir = mask_dir or MASK_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(scene.seed * 7919 + len(scene.objects))
    canvas = _background(IMAGE_SIZE, rng)
    mask_arr = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)

    for idx, obj in enumerate(scene.objects, start=1):
        patch = _render_object(obj, rng)
        canvas.paste(patch, (obj.x, obj.y), patch)

        alpha = np.array(patch.getchannel("A"), dtype=np.uint8) > 0
        region = mask_arr[obj.y:obj.y + patch.height, obj.x:obj.x + patch.width]
        value = min(255, idx * 20)
        region[alpha[: region.shape[0], : region.shape[1]]] = value

    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    # A gripper finger offset -> "incorrect placement" challenge is a visual offset
    if scene.challenge == "incorrect_placement" and scene.objects:
        host = scene.objects[0]
        for i, comp in enumerate(host.components):
            if comp in ("finger_left", "fastener", "sensor_pod", "guide_rail"):
                ox = host.x + int(host.width * 0.78) + 22
                oy = host.y + int(host.height * 0.30)
                od.rounded_rectangle([ox, oy, ox + 26, oy + 40], radius=4, fill=(90, 200, 190, 235))
                od.line([(ox, oy + 8), (ox + 26, oy + 8)], fill=(230, 250, 250, 255), width=2)
                break

    if scene.challenge == "occluded_component" and scene.objects:
        target = scene.objects[-1]
        od.rectangle(
            [target.x + int(target.width * 0.45), target.y - 10, target.x + target.width + 10, target.y + target.height + 10],
            fill=(26, 30, 38, 246),
        )
        od.line(
            [(target.x + int(target.width * 0.45), target.y - 10), (target.x + int(target.width * 0.45), target.y + target.height + 10)],
            fill=(70, 120, 150, 255), width=2,
        )

    canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
    _inspection_frame(ImageDraw.Draw(canvas), IMAGE_SIZE)

    img_path = out_dir / f"{scene.scene_id}.png"
    mask_path = mask_dir / f"{scene.scene_id}.png"
    canvas.save(img_path)
    Image.fromarray(mask_arr, mode="L").save(mask_path)

    scene.image_path = str(img_path)
    scene.notes.append(f"mask={mask_path.name}")
    return scene


def count_masked_objects(mask_path: str | Path) -> int:
    """Independently count instances from the mask (used by the validator)."""
    import cv2

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return 0
    unique = [v for v in np.unique(mask) if v != 0]
    return len(unique)


def render_scene_variants(
    scenes: list[SceneMetadata], out_dir: Path | None = None, mask_dir: Path | None = None
) -> list[SceneMetadata]:
    return [render_scene(s, out_dir=out_dir, mask_dir=mask_dir) for s in scenes]
