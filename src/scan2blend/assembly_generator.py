"""Universal Random Multi-Part 3D Assembly Generator ("3D LEGO" Factory).

Generates diverse, physically connected multi-part 3D objects composed of
arbitrary combinations of boxes, cylinders, cones, spheres, hollow shells,
bevels, subtractive Boolean holes/slots, and curved freeform accents.

Because the generator is category-free, CNNs trained on it learn universal
geometry (primitive types, part boundaries, cutouts, sharp edges) rather than
memorizing a narrow list of object classes.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .schema import AssemblySpec, CutterSpec, MaterialSpec, PartSpec, Transform3D

PALETTE: list[tuple[str, tuple[float, float, float], float, float]] = [
    ("slate_steel", (0.42, 0.50, 0.62), 0.35, 0.35),
    ("terracotta", (0.78, 0.42, 0.30), 0.05, 0.55),
    ("sage_polymer", (0.44, 0.64, 0.52), 0.05, 0.45),
    ("warm_brass", (0.78, 0.64, 0.34), 0.75, 0.28),
    ("cobalt_matte", (0.28, 0.46, 0.74), 0.10, 0.45),
    ("sand_ceramic", (0.82, 0.77, 0.68), 0.02, 0.40),
]


@dataclass
class _BBox:
    """Axis-aligned approximate bounding box in mm for placement & contact guarantees."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float

    @property
    def cx(self) -> float:
        return 0.5 * (self.x_min + self.x_max)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y_min + self.y_max)

    @property
    def cz(self) -> float:
        return 0.5 * (self.z_min + self.z_max)

    @property
    def sx(self) -> float:
        return self.x_max - self.x_min

    @property
    def sy(self) -> float:
        return self.y_max - self.y_min

    @property
    def sz(self) -> float:
        return self.z_max - self.z_min


def _pick_material(rng: random.Random, idx: int) -> MaterialSpec:
    name, rgb, metallic, roughness = PALETTE[idx % len(PALETTE)]
    return MaterialSpec(
        name=f"{name}_{idx}",
        color_rgb=rgb,
        metallic=metallic,
        roughness=roughness,
    )


def _r(rng: random.Random, lo: float, hi: float) -> float:
    return round(rng.uniform(lo, hi), 2)


def generate_random_assembly(
    seed: int,
    *,
    name: str | None = None,
    min_parts: int = 3,
    max_parts: int = 5,
    allow_freeform: bool = True,
    allow_cutters: bool = True,
) -> AssemblySpec:
    """Generate one random, connected, watertight multi-part AssemblySpec."""
    rng = random.Random(seed)
    parts: list[PartSpec] = []
    bboxes: dict[str, _BBox] = {}
    cutters: list[CutterSpec] = []

    color_offset = rng.randint(0, len(PALETTE) - 1)

    # 1. Base part resting on z = 0 (box or cylinder)
    base_kind = rng.choice(["box", "cylinder"])
    if base_kind == "box":
        sx = _r(rng, 70.0, 140.0)
        sy = _r(rng, 55.0, 110.0)
        sz = _r(rng, 18.0, 55.0)
        bevel_w = _r(rng, 2.0, 6.0) if rng.random() < 0.7 else 0.0
        # Only hollow tall boxes; solid bases support mounted parts cleanly
        shell_t = _r(rng, 3.5, 6.0) if (sz >= 36.0 and rng.random() < 0.35) else 0.0
        base = PartSpec(
            id="part_01_base",
            primitive="box",
            semantic_role="base",
            transform=Transform3D(center_mm=(0.0, 0.0, round(sz * 0.5, 2))),
            params={"sx": sx, "sy": sy, "sz": sz, "bevel_w": bevel_w, "shell_t": shell_t},
            material=_pick_material(rng, color_offset),
        )
        bboxes[base.id] = _BBox(-sx / 2, sx / 2, -sy / 2, sy / 2, 0.0, sz)
    else:
        radius = _r(rng, 32.0, 62.0)
        height = _r(rng, 18.0, 60.0)
        shell_t = _r(rng, 3.5, 6.0) if (height >= 38.0 and rng.random() < 0.35) else 0.0
        bevel_w = _r(rng, 1.5, 4.0) if (shell_t == 0.0 and rng.random() < 0.55) else 0.0
        base = PartSpec(
            id="part_01_base",
            primitive="cylinder",
            semantic_role="base",
            transform=Transform3D(center_mm=(0.0, 0.0, round(height * 0.5, 2))),
            params={"radius": radius, "height": height, "bevel_w": bevel_w, "shell_t": shell_t},
            material=_pick_material(rng, color_offset),
        )
        bboxes[base.id] = _BBox(-radius, radius, -radius, radius, 0.0, height)

    parts.append(base)
    base_is_hollow = base.params.get("shell_t", 0.0) > 0.0

    # 2. Add 2..(max_parts-1) attached parts with guaranteed contact
    n_total = rng.randint(min_parts, max_parts)
    used_freeform = False

    for idx in range(2, n_total + 1):
        # Choose a host part (prefer solid parts for stacking, or base for side mounting)
        solid_candidates = [
            p for p in parts if p.params.get("shell_t", 0.0) == 0.0 and p.primitive != "freeform"
        ]
        host = rng.choice(solid_candidates or [parts[0]])
        hb = bboxes[host.id]

        # Decide mount mode: top_stack or side_mount
        if host.id == base.id and base_is_hollow:
            mount_mode = "side_mount"
        else:
            mount_mode = rng.choice(["top_stack", "top_stack", "side_mount"])

        # Pick primitive type (include at most 1 freeform organic accent per assembly)
        prim_pool = ["box", "cylinder", "cone", "sphere"]
        if allow_freeform and not used_freeform and idx >= 3 and rng.random() < 0.45:
            prim = "freeform"
            used_freeform = True
        else:
            prim = rng.choice(prim_pool)

        part_id = f"part_{idx:02d}_{prim}"
        mat = _pick_material(rng, color_offset + idx - 1)
        embed = 2.0  # slight overlap (mm) so solids stay connected cleanly

        if prim == "box":
            sx = _r(rng, max(16.0, hb.sx * 0.28), max(22.0, hb.sx * 0.65))
            sy = _r(rng, max(16.0, hb.sy * 0.28), max(22.0, hb.sy * 0.65))
            sz = _r(rng, 18.0, 58.0)
            bevel_w = _r(rng, 1.2, 4.0) if rng.random() < 0.6 else 0.0
            if mount_mode == "top_stack":
                ox = _r(rng, -hb.sx * 0.18, hb.sx * 0.18)
                oy = _r(rng, -hb.sy * 0.18, hb.sy * 0.18)
                cx, cy, cz = round(hb.cx + ox, 2), round(hb.cy + oy, 2), round(hb.z_max + sz / 2 - embed, 2)
            else:
                side = rng.choice([-1.0, 1.0])
                cx = round((hb.x_max if side > 0 else hb.x_min) + side * (sx / 2 - embed), 2)
                cy = round(hb.cy, 2)
                cz = round(max(sz / 2, hb.cz), 2)
            part = PartSpec(
                id=part_id,
                primitive="box",
                semantic_role="block" if mount_mode == "top_stack" else "wing",
                transform=Transform3D(center_mm=(cx, cy, cz)),
                params={"sx": sx, "sy": sy, "sz": sz, "bevel_w": bevel_w, "shell_t": 0.0},
                material=mat,
            )
            bboxes[part_id] = _BBox(cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2, cz - sz / 2, cz + sz / 2)

        elif prim == "cylinder":
            r_max = max(12.0, min(hb.sx, hb.sy) * 0.35)
            radius = _r(rng, 9.0, r_max)
            height = _r(rng, 22.0, 70.0)
            bevel_w = _r(rng, 1.0, 2.5) if rng.random() < 0.5 else 0.0
            if mount_mode == "top_stack":
                ox = _r(rng, -hb.sx * 0.15, hb.sx * 0.15)
                oy = _r(rng, -hb.sy * 0.15, hb.sy * 0.15)
                cx, cy, cz = round(hb.cx + ox, 2), round(hb.cy + oy, 2), round(hb.z_max + height / 2 - embed, 2)
                rot = (0.0, 0.0, 0.0)
                bboxes[part_id] = _BBox(cx - radius, cx + radius, cy - radius, cy + radius, cz - height / 2, cz + height / 2)
            else:
                # Horizontal cylinder boss protruding from +X or -X side
                side = rng.choice([-1.0, 1.0])
                cx = round((hb.x_max if side > 0 else hb.x_min) + side * (height / 2 - embed), 2)
                cy = round(hb.cy, 2)
                cz = round(max(radius + 2.0, hb.cz), 2)
                rot = (0.0, 90.0, 0.0)
                bboxes[part_id] = _BBox(cx - height / 2, cx + height / 2, cy - radius, cy + radius, cz - radius, cz + radius)
            part = PartSpec(
                id=part_id,
                primitive="cylinder",
                semantic_role="column" if mount_mode == "top_stack" else "boss",
                transform=Transform3D(center_mm=(cx, cy, cz), rotation_deg=rot),
                params={"radius": radius, "height": height, "bevel_w": bevel_w, "shell_t": 0.0},
                material=mat,
            )

        elif prim == "cone":
            r_bottom = _r(rng, 12.0, max(16.0, min(hb.sx, hb.sy) * 0.38))
            r_top = _r(rng, 3.0, r_bottom * 0.65)
            height = _r(rng, 22.0, 56.0)
            cx = round(hb.cx, 2)
            cy = round(hb.cy, 2)
            cz = round(hb.z_max + height / 2 - embed, 2)
            part = PartSpec(
                id=part_id,
                primitive="cone",
                semantic_role="frustum_cap",
                transform=Transform3D(center_mm=(cx, cy, cz)),
                params={"r_bottom": r_bottom, "r_top": r_top, "height": height},
                material=mat,
            )
            bboxes[part_id] = _BBox(cx - r_bottom, cx + r_bottom, cy - r_bottom, cy + r_bottom, cz - height / 2, cz + height / 2)

        elif prim == "sphere":
            radius = _r(rng, 10.0, max(14.0, min(hb.sx, hb.sy) * 0.30))
            sx_s = _r(rng, 0.85, 1.25)
            sy_s = _r(rng, 0.85, 1.25)
            sz_s = _r(rng, 0.75, 1.15)
            rx, ry, rz = radius * sx_s, radius * sy_s, radius * sz_s
            if mount_mode == "top_stack":
                cx, cy, cz = round(hb.cx, 2), round(hb.cy, 2), round(hb.z_max + rz * 0.65, 2)
            else:
                side = rng.choice([-1.0, 1.0])
                cx = round((hb.x_max if side > 0 else hb.x_min) + side * rx * 0.65, 2)
                cy = round(hb.cy, 2)
                cz = round(max(rz + 1.0, hb.cz), 2)
            part = PartSpec(
                id=part_id,
                primitive="sphere",
                semantic_role="dome_knob",
                transform=Transform3D(center_mm=(cx, cy, cz)),
                params={"radius": radius, "scale_x": sx_s, "scale_y": sy_s, "scale_z": sz_s},
                material=mat,
            )
            bboxes[part_id] = _BBox(cx - rx, cx + rx, cy - ry, cy + ry, cz - rz, cz + rz)

        else:  # freeform curved/organic sub-part
            radius = _r(rng, 9.0, 16.0)
            height = _r(rng, 32.0, 56.0)
            bend_deg = _r(rng, 25.0, 55.0)
            twist_deg = _r(rng, 15.0, 50.0)
            taper = _r(rng, 0.15, 0.35)
            side = rng.choice([-1.0, 1.0])
            cx = round((hb.x_max if side > 0 else hb.x_min) + side * (radius * 0.65), 2)
            cy = round(hb.cy, 2)
            cz = round(max(height / 2, hb.cz + 4.0), 2)
            part = PartSpec(
                id=part_id,
                primitive="freeform",
                semantic_role="organic_accent",
                transform=Transform3D(center_mm=(cx, cy, cz)),
                params={
                    "radius": radius,
                    "height": height,
                    "bend_deg": bend_deg,
                    "twist_deg": twist_deg,
                    "taper": taper,
                },
                material=mat,
            )
            bboxes[part_id] = _BBox(cx - radius * 1.5, cx + radius * 1.5, cy - radius * 1.5, cy + radius * 1.5, cz - height / 2, cz + height / 2)

        parts.append(part)

    # 3. Add 1..2 subtractive Boolean cutouts (bores or slots) on solid boxes/cylinders
    if allow_cutters:
        cuttable = [
            p
            for p in parts
            if p.primitive in ("box", "cylinder") and p.params.get("shell_t", 0.0) == 0.0
        ]
        n_cuts = min(len(cuttable), rng.randint(1, 2))
        for c_idx, target in enumerate(rng.sample(cuttable, n_cuts), start=1):
            tb = bboxes[target.id]
            cut_kind = rng.choice(["cylinder", "box"]) if target.primitive == "box" else "cylinder"

            if cut_kind == "cylinder":
                # Decide vertical through-bore vs horizontal side bore
                if target.primitive == "box" and tb.sz >= 22.0 and rng.random() < 0.5:
                    # Horizontal Y-axis through-hole
                    r_bore = _r(rng, 5.0, min(tb.sx, tb.sz) * 0.25)
                    h_bore = round(tb.sy + 16.0, 2)
                    cutters.append(
                        CutterSpec(
                            id=f"cut_{c_idx:02d}_bore",
                            target_part_id=target.id,
                            cutter_type="cylinder",
                            transform=Transform3D(
                                center_mm=(round(tb.cx, 2), round(tb.cy, 2), round(tb.cz, 2)),
                                rotation_deg=(90.0, 0.0, 0.0),
                            ),
                            params={"radius": r_bore, "height": h_bore},
                        )
                    )
                else:
                    # Vertical Z-axis bore (offset slightly off-center if base has top parts)
                    r_bore = _r(rng, 5.0, min(tb.sx, tb.sy) * 0.22)
                    ox = _r(rng, -tb.sx * 0.22, tb.sx * 0.22) if target.id == base.id else 0.0
                    oy = _r(rng, -tb.sy * 0.22, tb.sy * 0.22) if target.id == base.id else 0.0
                    cutters.append(
                        CutterSpec(
                            id=f"cut_{c_idx:02d}_bore",
                            target_part_id=target.id,
                            cutter_type="cylinder",
                            transform=Transform3D(
                                center_mm=(round(tb.cx + ox, 2), round(tb.cy + oy, 2), round(tb.cz, 2)),
                                rotation_deg=(0.0, 0.0, 0.0),
                            ),
                            params={"radius": r_bore, "height": round(tb.sz + 16.0, 2)},
                        )
                    )
            else:
                # Rectangular slot cut cleanly through a box along Y
                slot_sx = _r(rng, tb.sx * 0.18, tb.sx * 0.34)
                slot_sy = round(tb.sy + 16.0, 2)
                slot_sz = _r(rng, max(8.0, tb.sz * 0.35), max(12.0, tb.sz * 0.55))
                cutters.append(
                    CutterSpec(
                        id=f"cut_{c_idx:02d}_slot",
                        target_part_id=target.id,
                        cutter_type="box",
                        transform=Transform3D(
                            center_mm=(round(tb.cx, 2), round(tb.cy, 2), round(tb.cz, 2)),
                            rotation_deg=(0.0, 0.0, 0.0),
                        ),
                        params={"sx": slot_sx, "sy": slot_sy, "sz": slot_sz},
                    )
                )

    return AssemblySpec(
        name=name or f"universal_obj_{seed:04d}",
        units="mm",
        parts=parts,
        cutters=cutters,
        metadata={
            "seed": seed,
            "generator": "universal_lego_v1",
            "part_count": len(parts),
            "cutter_count": len(cutters),
            "has_freeform": used_freeform,
        },
    )
