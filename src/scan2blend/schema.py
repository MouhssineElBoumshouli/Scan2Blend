"""Universal Multi-Part Parametric Intermediate Representation (IR).

Every reconstructed or synthetically generated 3D object is represented as a
validated `AssemblySpec` JSON. Both the Sculta CAD compiler and the native
Blender 5.3 Geometry Nodes / Modifier compiler consume this exact schema.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

PrimitiveType = Literal["box", "cylinder", "cone", "sphere", "freeform"]
CutterType = Literal["cylinder", "box"]


class Transform3D(BaseModel):
    """Right-handed Z-up transform in millimeters and Euler XYZ degrees."""

    center_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)


class MaterialSpec(BaseModel):
    """PBR material parameters shared between Sculta and Blender."""

    name: str = "mat_default"
    color_rgb: tuple[float, float, float] = (0.65, 0.72, 0.80)
    metallic: float = Field(default=0.1, ge=0.0, le=1.0)
    roughness: float = Field(default=0.4, ge=0.0, le=1.0)


class PartSpec(BaseModel):
    """One independently editable 3D part in an assembly."""

    id: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]*$")
    primitive: PrimitiveType
    semantic_role: str = "part"
    transform: Transform3D = Field(default_factory=Transform3D)
    params: dict[str, float] = Field(default_factory=dict)
    mesh_path: str | None = None
    material: MaterialSpec = Field(default_factory=MaterialSpec)

    @model_validator(mode="after")
    def validate_primitive_params(self) -> "PartSpec":
        p = self.params
        if self.primitive == "box":
            for k in ("sx", "sy", "sz"):
                if k not in p or p[k] <= 0:
                    raise ValueError(f"box part '{self.id}' requires positive '{k}'")
            p.setdefault("bevel_w", 0.0)
            p.setdefault("shell_t", 0.0)
        elif self.primitive == "cylinder":
            for k in ("radius", "height"):
                if k not in p or p[k] <= 0:
                    raise ValueError(f"cylinder part '{self.id}' requires positive '{k}'")
            p.setdefault("bevel_w", 0.0)
            p.setdefault("shell_t", 0.0)
        elif self.primitive == "cone":
            for k in ("r_bottom", "r_top", "height"):
                if k not in p or p[k] < 0:
                    raise ValueError(f"cone part '{self.id}' requires non-negative '{k}'")
            if p["height"] <= 0 or (p["r_bottom"] <= 0 and p["r_top"] <= 0):
                raise ValueError(f"cone part '{self.id}' has degenerate dimensions")
        elif self.primitive == "sphere":
            if "radius" not in p or p["radius"] <= 0:
                raise ValueError(f"sphere part '{self.id}' requires positive 'radius'")
            p.setdefault("scale_x", 1.0)
            p.setdefault("scale_y", 1.0)
            p.setdefault("scale_z", 1.0)
        elif self.primitive == "freeform":
            if self.mesh_path is None:
                for k in ("radius", "height"):
                    if k not in p or p[k] <= 0:
                        raise ValueError(
                            f"procedural freeform part '{self.id}' requires positive '{k}'"
                        )
                p.setdefault("bend_deg", 35.0)
                p.setdefault("twist_deg", 25.0)
                p.setdefault("taper", 0.25)
        return self


class CutterSpec(BaseModel):
    """Subtractive Boolean feature (bore, through-hole, slot) targeting one part."""

    id: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]*$")
    target_part_id: str
    cutter_type: CutterType
    transform: Transform3D = Field(default_factory=Transform3D)
    params: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_cutter_params(self) -> "CutterSpec":
        p = self.params
        if self.cutter_type == "cylinder":
            for k in ("radius", "height"):
                if k not in p or p[k] <= 0:
                    raise ValueError(f"cylinder cutter '{self.id}' requires positive '{k}'")
        elif self.cutter_type == "box":
            for k in ("sx", "sy", "sz"):
                if k not in p or p[k] <= 0:
                    raise ValueError(f"box cutter '{self.id}' requires positive '{k}'")
        return self


class AssemblySpec(BaseModel):
    """Complete universal multi-part 3D object specification."""

    schema_version: int = 1
    name: str = Field(pattern=r"^[a-zA-Z0-9_\-]+$")
    units: Literal["mm"] = "mm"
    parts: list[PartSpec] = Field(min_length=1)
    cutters: list[CutterSpec] = Field(default_factory=list)
    reference_scan_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_cutter_targets(self) -> "AssemblySpec":
        part_ids = {p.id for p in self.parts}
        if len(part_ids) != len(self.parts):
            raise ValueError("Part IDs must be unique within an AssemblySpec")
        for c in self.cutters:
            if c.target_part_id not in part_ids:
                raise ValueError(
                    f"Cutter '{c.id}' targets unknown part '{c.target_part_id}'"
                )
        return self

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> "AssemblySpec":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)
