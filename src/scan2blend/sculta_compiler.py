"""Compile a universal AssemblySpec IR into Sculta-Pipe and export CAD/mesh artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .schema import AssemblySpec, CutterSpec, PartSpec
from .sculta_runner import ScultaRunResult, run_sculta_eval


def _fmt(v: float) -> str:
    return f"{v:.4f}".rstrip("0").rstrip(".") or "0"


def _transform_ops(center_mm: tuple[float, float, float], rot_deg: tuple[float, float, float]) -> str:
    ops: list[str] = []
    rx, ry, rz = rot_deg
    if abs(rx) > 1e-4 or abs(ry) > 1e-4 or abs(rz) > 1e-4:
        ops.append(f"rot({_fmt(rx)}, {_fmt(ry)}, {_fmt(rz)})")
    cx, cy, cz = center_mm
    if abs(cx) > 1e-4 or abs(cy) > 1e-4 or abs(cz) > 1e-4:
        ops.append(f"move({_fmt(cx)}, {_fmt(cy)}, {_fmt(cz)})")
    return " | ".join(ops)


def _cutter_expr(cutter: CutterSpec) -> str:
    p = cutter.params
    if cutter.cutter_type == "cylinder":
        base = f"cyl({_fmt(p['radius'])}, {_fmt(p['height'])}, segs=40)"
    elif cutter.cutter_type == "box":
        base = f"box({_fmt(p['sx'])}, {_fmt(p['sy'])}, {_fmt(p['sz'])})"
    else:
        raise ValueError(f"Unsupported cutter type: {cutter.cutter_type}")

    xform = _transform_ops(cutter.transform.center_mm, cutter.transform.rotation_deg)
    return f"{base} | {xform}" if xform else base


def _resolve_mesh_path(mesh_path: str, base_dir: str | Path | None = None) -> str:
    p = Path(mesh_path)
    if not p.is_absolute() and base_dir is not None:
        p = (Path(base_dir) / p).resolve()
    return str(p).replace("\\", "/")


def _part_expr(
    part: PartSpec,
    cutters: list[CutterSpec],
    *,
    base_dir: str | Path | None = None,
) -> str:
    p = part.params
    ops: list[str] = []

    if part.primitive == "box":
        ops.append(f"box({_fmt(p['sx'])}, {_fmt(p['sy'])}, {_fmt(p['sz'])})")
        bevel_w = p.get("bevel_w", 0.0)
        shell_t = p.get("shell_t", 0.0)
        if bevel_w > 0.05:
            max_b = min(p["sx"], p["sy"], p["sz"]) * 0.22
            ops.append(f'bevel("vertical", {_fmt(min(bevel_w, max_b))}, segs=3)')
        if shell_t > 0.05:
            max_t = min(p["sx"], p["sy"], p["sz"]) * 0.25
            ops.append(f"shell({_fmt(min(shell_t, max_t))}, open_top=true)")

    elif part.primitive == "cylinder":
        ops.append(f"cyl({_fmt(p['radius'])}, {_fmt(p['height'])}, segs=48)")
        shell_t = p.get("shell_t", 0.0)
        bevel_w = p.get("bevel_w", 0.0)
        if shell_t > 0.05:
            max_t = min(p["radius"] * 0.45, p["height"] * 0.3)
            ops.append(f"shell({_fmt(min(shell_t, max_t))}, open_top=true)")
        elif bevel_w > 0.05:
            max_b = min(p["radius"], p["height"]) * 0.2
            ops.append(f'bevel("top_rim", {_fmt(min(bevel_w, max_b))}, segs=2)')

    elif part.primitive == "cone":
        ops.append(
            f"cone({_fmt(p['r_bottom'])}, {_fmt(p['r_top'])}, {_fmt(p['height'])}, segs=48)"
        )

    elif part.primitive == "sphere":
        ops.append(f"sphere({_fmt(p['radius'])}, segs=36, rings=24)")
        sx, sy, sz = p.get("scale_x", 1.0), p.get("scale_y", 1.0), p.get("scale_z", 1.0)
        if abs(sx - 1.0) > 1e-3 or abs(sy - 1.0) > 1e-3 or abs(sz - 1.0) > 1e-3:
            ops.append(f"scale({_fmt(sx)}, {_fmt(sy)}, {_fmt(sz)})")

    elif part.primitive == "freeform":
        if part.mesh_path:
            escaped = _resolve_mesh_path(part.mesh_path, base_dir)
            ops.append(f'load("{escaped}") | remesh(voxel_size=0.0)')
        else:
            ops.append(f"cyl({_fmt(p['radius'])}, {_fmt(p['height'])}, segs=28)")
            taper = p.get("taper", 0.0)
            bend = p.get("bend_deg", 0.0)
            twist = p.get("twist_deg", 0.0)
            if abs(taper) > 1e-3:
                ops.append(f'deform("taper", axis=z, factor={_fmt(taper)}, subdivs=6)')
            if abs(bend) > 1e-2:
                ops.append(f'deform("bend", axis=z, angle={_fmt(bend)}, subdivs=6)')
            if abs(twist) > 1e-2:
                ops.append(f'deform("twist", axis=z, angle={_fmt(twist)}, subdivs=6)')
            ops.append("smooth(angle=45)")
    else:
        raise ValueError(f"Unsupported primitive: {part.primitive}")

    xform = _transform_ops(part.transform.center_mm, part.transform.rotation_deg)
    if xform:
        ops.append(xform)

    for c in cutters:
        ops.append(f"cut(_{c.id})")

    m = part.material
    r, g, b = m.color_rgb
    ops.append(
        f'mat("{m.name}", color=({_fmt(r)}, {_fmt(g)}, {_fmt(b)}), '
        f"metallic={_fmt(m.metallic)}, roughness={_fmt(m.roughness)})"
    )
    return "\n  | ".join(ops)


def compile_to_sculta_pipe(
    spec: AssemblySpec,
    *,
    base_dir: str | Path | None = None,
) -> str:
    """Emit a deterministic, strictly watertight Sculta-Pipe script from AssemblySpec."""
    lines: list[str] = [
        f"# Auto-compiled from AssemblySpec '{spec.name}' (schema v{spec.schema_version})",
        f'units("{spec.units}")',
        "",
    ]

    cutters_by_target: dict[str, list[CutterSpec]] = {}
    for c in spec.cutters:
        cutters_by_target.setdefault(c.target_part_id, []).append(c)

    if spec.cutters:
        lines.append("# Subtractive Boolean cutters (prefixed with _ so they stay hidden)")
        for c in spec.cutters:
            lines.append(f"_{c.id} = {_cutter_expr(c)}")
        lines.append("")

    lines.append("# Independently named solid parts")
    for part in spec.parts:
        part_cutters = cutters_by_target.get(part.id, [])
        lines.append(f"{part.id} = {_part_expr(part, part_cutters, base_dir=base_dir)}")
        lines.append("")

    return "\n".join(lines)


@dataclass
class CompiledAssemblyArtifacts:
    script_path: Path
    glb_path: Path
    step_path: Path | None
    preview_png_path: Path | None
    part_mesh_paths: dict[str, Path]
    sculta_result: ScultaRunResult


def export_world_part_meshes(
    spec: AssemblySpec,
    parts_dir: str | Path,
    *,
    strict: bool = True,
    base_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Export each part in WORLD coordinates (mm) with its Boolean cutters applied.

    Used by Phase 2's Virtual Bad Scanner and ground-truth raycaster/voxelizer so
    every ray hit and occupied voxel maps cleanly to its exact part instance ID.
    """
    out = Path(parts_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    mesh_base = Path(base_dir).resolve() if base_dir is not None else out.parent

    cutters_by_target: dict[str, list[CutterSpec]] = {}
    for c in spec.cutters:
        cutters_by_target.setdefault(c.target_part_id, []).append(c)

    result_paths: dict[str, Path] = {}
    for part in spec.parts:
        part_cutters = cutters_by_target.get(part.id, [])
        single_spec = AssemblySpec(
            name=f"{spec.name}_{part.id}",
            units=spec.units,
            parts=[part],
            cutters=part_cutters,
        )
        script = compile_to_sculta_pipe(single_spec, base_dir=mesh_base)
        part_stl = out / f"{part.id}.stl"
        res = run_sculta_eval(
            script,
            out_paths=[part_stl],
            scene=False,
            strict=strict,
            unit=spec.units,
            cwd=mesh_base,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Sculta world-part export failed for '{part.id}': {res.stderr}"
            )
        result_paths[part.id] = part_stl
    return result_paths


def build_sculta_artifacts(
    spec: AssemblySpec,
    out_dir: str | Path,
    *,
    export_step: bool = True,
    export_preview: bool = True,
    export_freeform_meshes: bool = True,
    export_all_part_meshes: bool = False,
    strict: bool = True,
) -> CompiledAssemblyArtifacts:
    """Compile an AssemblySpec with Sculta and export GLB, optional STEP/PNG, and part meshes."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    script = compile_to_sculta_pipe(spec, base_dir=out)
    script_path = out / f"{spec.name}.sculta"
    script_path.write_text(script, encoding="utf-8")

    glb_path = out / f"{spec.name}.glb"
    out_paths: list[Path] = [glb_path]
    step_path: Path | None = None
    if export_step:
        step_path = out / f"{spec.name}.step"
        out_paths.append(step_path)

    preview_path = out / f"{spec.name}_sculta_quad.png" if export_preview else None

    res = run_sculta_eval(
        script,
        out_paths=out_paths,
        render_path=preview_path,
        render_view="quad",
        scene=True,
        strict=strict,
        unit=spec.units,
        cwd=out,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Sculta eval failed (exit {res.returncode}) for '{spec.name}':\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )

    part_mesh_paths: dict[str, Path] = {}
    parts_dir = out / "parts"
    for part in spec.parts:
        should_export = export_all_part_meshes or (
            export_freeform_meshes and part.primitive == "freeform"
        )
        if not should_export:
            continue
        parts_dir.mkdir(parents=True, exist_ok=True)
        part_obj = parts_dir / f"{part.id}.obj"
        if part.mesh_path:
            resolved_src = Path(_resolve_mesh_path(part.mesh_path, out)).resolve()
            if resolved_src == part_obj.resolve() and part_obj.is_file():
                part_mesh_paths[part.id] = part_obj
                continue
        # Export the part in its local frame (origin-centered) so Blender can place & deform it cleanly!
        local_part = part.model_copy(
            update={"transform": part.transform.model_copy(update={"center_mm": (0.0, 0.0, 0.0), "rotation_deg": (0.0, 0.0, 0.0)})}
        )
        local_spec = AssemblySpec(
            name=f"{spec.name}_{part.id}",
            units=spec.units,
            parts=[local_part],
            cutters=[],
        )
        part_script = compile_to_sculta_pipe(local_spec, base_dir=out)
        part_res = run_sculta_eval(
            part_script,
            out_paths=[part_obj],
            scene=False,
            strict=strict,
            unit=spec.units,
            cwd=out,
        )
        if part_res.returncode != 0:
            raise RuntimeError(
                f"Sculta single-part export failed for '{part.id}': {part_res.stderr}"
            )
        part_mesh_paths[part.id] = part_obj

    return CompiledAssemblyArtifacts(
        script_path=script_path,
        glb_path=glb_path,
        step_path=step_path,
        preview_png_path=preview_path,
        part_mesh_paths=part_mesh_paths,
        sculta_result=res,
    )
