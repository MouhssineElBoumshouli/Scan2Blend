"""Regression tests for the 3 Codex PR #2 review findings:

1. P1 (feature_extract.py): Per-part containment voxel labeling & overlap ownership.
2. P2 (sculta_compiler.py): Freeform relative mesh path resolution against artifact dir.
3. P2 (reconstruct.py): Full 3D cylinder axis estimation & local-frame fitting.
"""

from __future__ import annotations

import importlib
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Allow running pure geometry/compiler unit tests even in minimal environments without open3d
_HAS_REAL_OPEN3D = importlib.util.find_spec("open3d") is not None
_INSTALLED_O3D_STUB = False
if not _HAS_REAL_OPEN3D and "open3d" not in sys.modules:
    _o3d_stub = types.ModuleType("open3d")
    _o3d_stub.t = types.SimpleNamespace(geometry=types.SimpleNamespace(RaycastingScene=object, TriangleMesh=object))
    _o3d_stub.core = types.SimpleNamespace(Tensor=lambda arr, dtype=None: np.asarray(arr), Dtype=types.SimpleNamespace(Float32=np.float32))
    _o3d_stub.io = types.SimpleNamespace()
    _o3d_stub.utility = types.SimpleNamespace(Vector3dVector=lambda x: x)
    _o3d_stub.geometry = types.SimpleNamespace()
    sys.modules["open3d"] = _o3d_stub
    _INSTALLED_O3D_STUB = True

from scan2blend.canonicalize import CanonicalTransform  # noqa: E402
from scan2blend.feature_extract import (  # noqa: E402
    _assign_voxel_part_ids,
    extract_ground_truth_targets,
)
from scan2blend.reconstruct import _axis_to_frame_and_euler, _fit_cylinder  # noqa: E402
from scan2blend.scan_simulator import PRIMITIVE_TO_CLASS  # noqa: E402
from scan2blend.schema import AssemblySpec, MaterialSpec, PartSpec, Transform3D  # noqa: E402
from scan2blend.sculta_compiler import (  # noqa: E402
    build_sculta_artifacts,
    compile_to_sculta_pipe,
    export_world_part_meshes,
)
from scan2blend.sculta_runner import ScultaRunResult  # noqa: E402

if _INSTALLED_O3D_STUB:
    sys.modules.pop("open3d", None)


def _sample_solid_cylinder(
    radius: float,
    height: float,
    rot_deg: tuple[float, float, float],
    center_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    step: float = 2.0,
) -> np.ndarray:
    """Create a dense grid of voxel points inside a solid cylinder rotated by extrinsic XYZ Euler."""
    xs = np.arange(-radius, radius + step * 0.5, step)
    ys = np.arange(-radius, radius + step * 0.5, step)
    zs = np.arange(-height * 0.5, height * 0.5 + step * 0.5, step)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
    pts = pts[(pts[:, 0] ** 2 + pts[:, 1] ** 2) <= radius**2]
    R = Rotation.from_euler("xyz", list(rot_deg), degrees=True).as_matrix()
    return pts @ R.T + np.asarray(center_mm, dtype=np.float64)


def _sample_hollow_cylinder(
    radius: float,
    height: float,
    wall_t: float,
    center_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    step: float = 2.5,
) -> np.ndarray:
    """Create dense points on an open-top hollow vertical cylinder."""
    xs = np.arange(-radius, radius + step * 0.5, step)
    ys = np.arange(-radius, radius + step * 0.5, step)
    zs = np.arange(-height * 0.5, height * 0.5 + step * 0.5, step)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
    r = np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2)
    in_outer = r <= radius
    in_cavity = (r < (radius - wall_t)) & (pts[:, 2] > (-height * 0.5 + wall_t))
    pts = pts[in_outer & (~in_cavity)]
    return pts + np.asarray(center_mm, dtype=np.float64)


class VoxelContainmentLabelTests(unittest.TestCase):
    def test_assign_voxel_uses_containment_not_nearest_surface(self) -> None:
        # Codex P1 scenario:
        #   Part 0 = base box ending at Z=50
        #   Part 1 = radius-10 sphere centered at Z=56.5 (bottom at Z=46.5)
        # Voxel 0 (Z=42): inside Part 0 ONLY, even though Part 1 surface is closer (4.5mm vs 8mm).
        # Voxel 1 (Z=47): inside BOTH Part 0 and Part 1; deeper in Part 0 (3mm vs 0.5mm).
        # Voxel 2 (Z=49.5): inside BOTH Part 0 and Part 1; deeper in Part 1 (3mm vs 0.5mm).
        # Voxel 3 (padding voxel outside both): falls back to nearest_surface_ids (Part 1).
        part_contained = np.array(
            [
                [True, True, True, False],  # Part 0 (base)
                [False, True, True, False],  # Part 1 (sphere)
            ],
            dtype=bool,
        )
        part_surface_distances = np.array(
            [
                [8.0, 3.0, 0.5, 5.0],  # dist to Part 0 boundary
                [4.5, 0.5, 3.0, 0.2],  # dist to Part 1 boundary
            ],
            dtype=np.float32,
        )
        nearest_surface_ids = np.array([1, 1, 0, 1], dtype=np.int32)

        assigned = _assign_voxel_part_ids(
            part_contained,
            part_surface_distances,
            nearest_surface_ids,
        )
        np.testing.assert_array_equal(assigned, np.array([0, 0, 1, 1], dtype=np.int32))

    def test_overlap_never_leaks_to_non_containing_third_part(self) -> None:
        # Voxel inside Part 0 and Part 2, NOT inside Part 1 (even though Part 1 has huge distance value)
        part_contained = np.array([[True], [False], [True]], dtype=bool)
        part_surface_distances = np.array([[1.0], [99.0], [2.5]], dtype=np.float32)
        assigned = _assign_voxel_part_ids(part_contained, part_surface_distances, np.array([1]))
        self.assertEqual(int(assigned[0]), 2)

    def test_extract_ground_truth_targets_mocked_scene_containment_and_overlap(self) -> None:
        """Exercises the full extract_ground_truth_targets voxel path with analytic box+sphere scenes."""
        from scan2blend import feature_extract as fe

        class _FakeTensor:
            def __init__(self, arr: np.ndarray) -> None:
                self._arr = np.asarray(arr, dtype=np.float32)

            def numpy(self) -> np.ndarray:
                return self._arr

        class _FakeMesh:
            def __init__(self, kind: str) -> None:
                self.kind = kind
                self.vertices = np.zeros((1, 3), dtype=np.float64)

        def _box_sdf(pts: np.ndarray) -> np.ndarray:
            # Canonical box: X,Y in [-0.3, 0.3], Z in [-0.35, +0.15] (corresponds to Z=0..50mm at center=35, scale=100)
            c = np.array([0.0, 0.0, -0.10], dtype=np.float32)
            h = np.array([0.30, 0.30, 0.25], dtype=np.float32)
            d = np.abs(pts - c) - h
            outside = np.linalg.norm(np.maximum(d, 0.0), axis=1)
            inside = np.minimum(np.maximum(np.maximum(d[:, 0], d[:, 1]), d[:, 2]), 0.0)
            return outside + inside

        def _sphere_sdf(pts: np.ndarray) -> np.ndarray:
            # Canonical sphere: R=0.10 centered at (0, 0, +0.215) (Z=56.5mm -> overlaps box Z=[0.115..0.15])
            c = np.array([0.0, 0.0, 0.215], dtype=np.float32)
            return np.linalg.norm(pts - c, axis=1) - 0.10

        def _sdf_for(kind: str, pts: np.ndarray) -> np.ndarray:
            return _box_sdf(pts) if kind == "box" else _sphere_sdf(pts)

        class _FakeScene:
            def __init__(self) -> None:
                self.kinds: list[str] = []

            def add_triangles(self, t_mesh: _FakeMesh) -> None:
                self.kinds.append(t_mesh.kind)

            def cast_rays(self, rays: _FakeTensor) -> dict[str, _FakeTensor]:
                shape = rays.numpy().shape[:2]
                return {
                    "t_hit": _FakeTensor(np.full(shape, np.inf, dtype=np.float32)),
                    "geometry_ids": _FakeTensor(np.full(shape, 999, dtype=np.float32)),
                }

            def compute_occupancy(self, pts_t: _FakeTensor) -> _FakeTensor:
                pts = pts_t.numpy()
                sdfs = np.stack([_sdf_for(k, pts) for k in self.kinds], axis=0)
                return _FakeTensor(np.any(sdfs <= 0.0, axis=0).astype(np.float32))

            def compute_distance(self, pts_t: _FakeTensor) -> _FakeTensor:
                pts = pts_t.numpy()
                dists = np.stack([np.abs(_sdf_for(k, pts)) for k in self.kinds], axis=0)
                return _FakeTensor(np.min(dists, axis=0).astype(np.float32))

            def compute_closest_points(self, pts_t: _FakeTensor) -> dict[str, _FakeTensor]:
                pts = pts_t.numpy()
                dists = np.stack([np.abs(_sdf_for(k, pts)) for k in self.kinds], axis=0)
                return {"geometry_ids": _FakeTensor(np.argmin(dists, axis=0).astype(np.float32))}

        fake_o3d = types.SimpleNamespace(
            t=types.SimpleNamespace(
                geometry=types.SimpleNamespace(
                    RaycastingScene=_FakeScene,
                    TriangleMesh=types.SimpleNamespace(from_legacy=lambda m: m),
                )
            ),
            core=types.SimpleNamespace(
                Tensor=lambda arr, dtype=None: _FakeTensor(arr),
                Dtype=types.SimpleNamespace(Float32=np.float32),
            ),
            io=types.SimpleNamespace(
                read_triangle_mesh=lambda p: _FakeMesh("box" if "base" in str(p) else "sphere")
            ),
            utility=types.SimpleNamespace(Vector3dVector=lambda x: x),
        )

        mat = MaterialSpec(name="m", color_rgb=(0.5, 0.5, 0.5))
        spec = AssemblySpec(
            name="base_sphere",
            parts=[
                PartSpec(
                    id="part_01_base",
                    primitive="box",
                    transform=Transform3D(center_mm=(0.0, 0.0, 25.0)),
                    params={"sx": 60.0, "sy": 60.0, "sz": 50.0},
                    material=mat,
                ),
                PartSpec(
                    id="part_02_sphere",
                    primitive="sphere",
                    transform=Transform3D(center_mm=(0.0, 0.0, 56.5)),
                    params={"radius": 10.0},
                    material=mat,
                ),
            ],
        )
        xform = CanonicalTransform(
            rotation_3x3=np.eye(3).tolist(),
            center_mm=[0.0, 0.0, 35.0],
            scale_mm=100.0,
        )

        with patch.object(fe, "o3d", fake_o3d):
            targets = extract_ground_truth_targets(
                spec,
                {"part_01_base": Path("base.stl"), "part_02_sphere": Path("sphere.stl")},
                xform,
                np.eye(3),
                img_size=8,
                grid_size=32,
            )

        vox_lin = (np.arange(32, dtype=np.float64) + 0.5) / 32 - 0.5
        ix = int(np.argmin(np.abs(vox_lin - 0.0)))
        iy = int(np.argmin(np.abs(vox_lin - 0.0)))
        # Z=42mm -> canon Z=+0.07 (inside box only, closer to sphere surface 0.045 than box top 0.08)
        iz_base = int(np.argmin(np.abs(vox_lin - 0.07)))
        self.assertEqual(int(targets.vox_target_occ[ix, iy, iz_base]), 1)
        self.assertEqual(int(targets.vox_target_part[ix, iy, iz_base]), 1)
        self.assertEqual(int(targets.vox_target_prim[ix, iy, iz_base]), PRIMITIVE_TO_CLASS["box"])

        # Z=60mm -> canon Z=+0.25 (inside sphere only)
        iz_sphere = int(np.argmin(np.abs(vox_lin - 0.25)))
        self.assertEqual(int(targets.vox_target_occ[ix, iy, iz_sphere]), 1)
        self.assertEqual(int(targets.vox_target_part[ix, iy, iz_sphere]), 2)
        self.assertEqual(int(targets.vox_target_prim[ix, iy, iz_sphere]), PRIMITIVE_TO_CLASS["sphere"])

    @unittest.skipUnless(_HAS_REAL_OPEN3D, "open3d not installed")
    def test_extract_ground_truth_targets_real_open3d_base_and_sphere(self) -> None:
        import open3d as o3d

        # Base box: X,Y in [-30, 30], Z in [0, 50]; Sphere: R=10 at (0, 0, 56.5)
        box_mesh = o3d.geometry.TriangleMesh.create_box(60.0, 60.0, 50.0)
        box_mesh.translate([-30.0, -30.0, 0.0])
        sphere_mesh = o3d.geometry.TriangleMesh.create_sphere(radius=10.0, resolution=20)
        sphere_mesh.translate([0.0, 0.0, 56.5])

        mat = MaterialSpec(name="m", color_rgb=(0.5, 0.5, 0.5))
        spec = AssemblySpec(
            name="base_sphere",
            parts=[
                PartSpec(
                    id="part_01_base",
                    primitive="box",
                    transform=Transform3D(center_mm=(0.0, 0.0, 25.0)),
                    params={"sx": 60.0, "sy": 60.0, "sz": 50.0},
                    material=mat,
                ),
                PartSpec(
                    id="part_02_sphere",
                    primitive="sphere",
                    transform=Transform3D(center_mm=(0.0, 0.0, 56.5)),
                    params={"radius": 10.0},
                    material=mat,
                ),
            ],
        )

        # Canonical transform mapping [0, 0, 35] -> origin, scale=100mm
        xform = CanonicalTransform(
            rotation_3x3=np.eye(3).tolist(),
            center_mm=[0.0, 0.0, 35.0],
            scale_mm=100.0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            p_box = tmp_p / "base.stl"
            p_sph = tmp_p / "sphere.stl"
            box_mesh.compute_vertex_normals()
            sphere_mesh.compute_vertex_normals()
            o3d.io.write_triangle_mesh(str(p_box), box_mesh)
            o3d.io.write_triangle_mesh(str(p_sph), sphere_mesh)

            targets = extract_ground_truth_targets(
                spec,
                {"part_01_base": p_box, "part_02_sphere": p_sph},
                xform,
                np.eye(3),
                img_size=32,
                grid_size=32,
            )

        # Check voxel nearest to world (0, 0, 42) -> canon (0, 0, 0.07)
        grid = 32
        vox_lin = (np.arange(grid, dtype=np.float64) + 0.5) / grid - 0.5
        ix = int(np.argmin(np.abs(vox_lin - 0.0)))
        iy = int(np.argmin(np.abs(vox_lin - 0.0)))
        iz = int(np.argmin(np.abs(vox_lin - 0.07)))
        self.assertEqual(int(targets.vox_target_occ[ix, iy, iz]), 1)
        self.assertEqual(int(targets.vox_target_part[ix, iy, iz]), 1)  # base, NOT sphere (2)
        self.assertEqual(int(targets.vox_target_prim[ix, iy, iz]), PRIMITIVE_TO_CLASS["box"])


class ScultaFreeformPathTests(unittest.TestCase):
    def _make_freeform_spec(self, mesh_path: str = "parts/part_01_freeform.obj") -> AssemblySpec:
        mat = MaterialSpec(name="org", color_rgb=(0.5, 0.5, 0.5))
        return AssemblySpec(
            name="freeform_obj",
            parts=[
                PartSpec(
                    id="part_01_freeform",
                    primitive="freeform",
                    transform=Transform3D(center_mm=(0.0, 0.0, 20.0)),
                    params={},
                    mesh_path=mesh_path,
                    material=mat,
                )
            ],
        )

    def test_compile_to_sculta_pipe_resolves_relative_mesh_path_with_base_dir(self) -> None:
        spec = self._make_freeform_spec("parts/part_01_freeform.obj")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp).resolve()
            script_default = compile_to_sculta_pipe(spec)
            self.assertIn('load("parts/part_01_freeform.obj")', script_default)

            script_resolved = compile_to_sculta_pipe(spec, base_dir=out_dir)
            expected = str((out_dir / "parts" / "part_01_freeform.obj").resolve()).replace("\\", "/")
            self.assertIn(f'load("{expected}")', script_resolved)

    def test_build_sculta_artifacts_sets_cwd_resolves_paths_and_avoids_self_clobber(self) -> None:
        spec = self._make_freeform_spec("parts/part_01_freeform.obj")
        calls: list[dict[str, object]] = []

        def _fake_eval(script_text: str, **kwargs: object) -> ScultaRunResult:
            calls.append({"script": script_text, "kwargs": kwargs})
            return ScultaRunResult(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = (Path(tmp) / "nested_out").resolve()
            existing_obj = out_dir / "parts" / "part_01_freeform.obj"
            existing_obj.parent.mkdir(parents=True, exist_ok=True)
            existing_obj.write_text("# dummy obj\n", encoding="utf-8")

            with patch("scan2blend.sculta_compiler.run_sculta_eval", side_effect=_fake_eval):
                artifacts = build_sculta_artifacts(spec, out_dir, export_step=False, export_preview=False)

            # Should NOT re-export parts/part_01_freeform.obj over itself
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["kwargs"]["cwd"], out_dir)
            expected = str(existing_obj.resolve()).replace("\\", "/")
            self.assertIn(f'load("{expected}")', str(calls[0]["script"]))
            self.assertEqual(artifacts.part_mesh_paths["part_01_freeform"], existing_obj)

    def test_build_sculta_artifacts_single_part_export_uses_cwd_and_resolved_path(self) -> None:
        spec = self._make_freeform_spec("raw/source_part.obj")
        calls: list[dict[str, object]] = []

        def _fake_eval(script_text: str, **kwargs: object) -> ScultaRunResult:
            calls.append({"script": script_text, "kwargs": kwargs})
            return ScultaRunResult(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = (Path(tmp) / "recon_out").resolve()
            src_obj = out_dir / "raw" / "source_part.obj"
            src_obj.parent.mkdir(parents=True, exist_ok=True)
            src_obj.write_text("# dummy obj\n", encoding="utf-8")

            with patch("scan2blend.sculta_compiler.run_sculta_eval", side_effect=_fake_eval):
                build_sculta_artifacts(spec, out_dir, export_step=False, export_preview=False)

            self.assertEqual(len(calls), 2)
            expected = str(src_obj.resolve()).replace("\\", "/")
            for call in calls:
                self.assertEqual(call["kwargs"]["cwd"], out_dir)
                self.assertIn(f'load("{expected}")', str(call["script"]))

    def test_export_world_part_meshes_resolves_relative_mesh_path(self) -> None:
        spec = self._make_freeform_spec("parts/part_01_freeform.obj")
        calls: list[dict[str, object]] = []

        def _fake_eval(script_text: str, **kwargs: object) -> ScultaRunResult:
            calls.append({"script": script_text, "kwargs": kwargs})
            return ScultaRunResult(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp).resolve()
            parts_dir = out_root / "world_parts"
            with patch("scan2blend.sculta_compiler.run_sculta_eval", side_effect=_fake_eval):
                export_world_part_meshes(spec, parts_dir, base_dir=out_root)

            self.assertEqual(len(calls), 1)
            expected = str((out_root / "parts" / "part_01_freeform.obj").resolve()).replace("\\", "/")
            self.assertEqual(calls[0]["kwargs"]["cwd"], out_root)
            self.assertIn(f'load("{expected}")', str(calls[0]["script"]))


class Cylinder3DFittingTests(unittest.TestCase):
    def _mat(self) -> MaterialSpec:
        return MaterialSpec(name="steel", color_rgb=(0.5, 0.5, 0.5))

    def _axis_angle_deg(self, rot_deg: tuple[float, float, float], expected_axis: np.ndarray) -> float:
        R = Rotation.from_euler("xyz", list(rot_deg), degrees=True).as_matrix()
        fitted_axis = R @ np.array([0.0, 0.0, 1.0])
        u_exp = expected_axis / np.linalg.norm(expected_axis)
        dot = min(1.0, abs(float(np.dot(fitted_axis, u_exp))))
        return math.degrees(math.acos(dot))

    def test_horizontal_cylinder_yawed_45_deg_elongated(self) -> None:
        # Codex P2 exact failure case: horizontal cylinder yawed 45 deg
        pts = _sample_solid_cylinder(radius=12.0, height=48.0, rot_deg=(0.0, 90.0, 45.0), center_mm=(15.0, -10.0, 30.0))
        part = _fit_cylinder(pts, "boss_45", self._mat())

        expected_axis = np.array([math.cos(math.radians(45.0)), math.sin(math.radians(45.0)), 0.0])
        err_deg = self._axis_angle_deg(part.transform.rotation_deg, expected_axis)
        self.assertLess(err_deg, 2.5, f"Expected ~45-deg horizontal axis, got rot={part.transform.rotation_deg}")
        self.assertAlmostEqual(part.params["radius"], 12.0, delta=1.5)
        self.assertAlmostEqual(part.params["height"], 48.0, delta=3.0)
        np.testing.assert_allclose(part.transform.center_mm, (15.0, -10.0, 30.0), atol=1.5)

    def test_horizontal_cylinder_yawed_45_deg_isotropic_inertia(self) -> None:
        # Hardest aspect ratio: H ~= sqrt(3)*R so all 3 PCA eigenvalues are nearly equal
        pts = _sample_solid_cylinder(radius=20.0, height=35.0, rot_deg=(0.0, 90.0, 45.0), center_mm=(0.0, 0.0, 20.0))
        part = _fit_cylinder(pts, "iso_45", self._mat())

        expected_axis = np.array([math.cos(math.radians(45.0)), math.sin(math.radians(45.0)), 0.0])
        err_deg = self._axis_angle_deg(part.transform.rotation_deg, expected_axis)
        self.assertLess(err_deg, 4.0, f"Expected ~45-deg horizontal axis, got rot={part.transform.rotation_deg}")
        self.assertAlmostEqual(part.params["radius"], 20.0, delta=2.0)
        self.assertAlmostEqual(part.params["height"], 35.0, delta=3.0)

    def test_arbitrary_tilted_3d_cylinder(self) -> None:
        pts = _sample_solid_cylinder(radius=14.0, height=54.0, rot_deg=(0.0, 35.0, 120.0), center_mm=(-5.0, 8.0, 25.0))
        part = _fit_cylinder(pts, "tilted_3d", self._mat())

        R_true = Rotation.from_euler("xyz", [0.0, 35.0, 120.0], degrees=True).as_matrix()
        expected_axis = R_true @ np.array([0.0, 0.0, 1.0])
        err_deg = self._axis_angle_deg(part.transform.rotation_deg, expected_axis)
        self.assertLess(err_deg, 2.5, f"Expected tilted 3D axis, got rot={part.transform.rotation_deg}")
        self.assertAlmostEqual(part.params["radius"], 14.0, delta=1.5)
        self.assertAlmostEqual(part.params["height"], 54.0, delta=3.0)

    def test_vertical_tall_and_squat_disk_cylinders(self) -> None:
        tall = _sample_solid_cylinder(radius=22.0, height=64.0, rot_deg=(0.0, 0.0, 0.0), center_mm=(0.0, 0.0, 32.0))
        part_tall = _fit_cylinder(tall, "tall_z", self._mat())
        self.assertEqual(part_tall.transform.rotation_deg, (0.0, 0.0, 0.0))
        # Outer-65%-annulus least-squares radius on a solid cylinder is ~0.90*R
        self.assertAlmostEqual(part_tall.params["radius"], 22.0, delta=2.8)
        self.assertAlmostEqual(part_tall.params["height"], 64.0, delta=3.0)

        disk = _sample_solid_cylinder(radius=48.0, height=20.0, rot_deg=(0.0, 0.0, 0.0), center_mm=(0.0, 0.0, 10.0), step=2.5)
        part_disk = _fit_cylinder(disk, "disk_z", self._mat())
        self.assertEqual(part_disk.transform.rotation_deg, (0.0, 0.0, 0.0))
        self.assertAlmostEqual(part_disk.params["radius"], 48.0, delta=6.0)
        self.assertAlmostEqual(part_disk.params["height"], 20.0, delta=3.0)

    def test_hollow_open_top_vertical_cylinder_still_detects_shell(self) -> None:
        pts = _sample_hollow_cylinder(radius=36.0, height=84.0, wall_t=4.5, center_mm=(0.0, 0.0, 42.0))
        part = _fit_cylinder(pts, "glass", self._mat(), raw_pts_mm=pts)
        self.assertEqual(part.transform.rotation_deg, (0.0, 0.0, 0.0))
        self.assertGreater(part.params["shell_t"], 0.0)
        self.assertAlmostEqual(part.params["radius"], 36.0, delta=2.0)

    def test_axis_to_frame_matches_scipy_extrinsic_xyz(self) -> None:
        for vec in ([0, 0, 1], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0.4, -0.7, 0.6]):
            R, rot_deg = _axis_to_frame_and_euler(np.asarray(vec, dtype=np.float64))
            R_scipy = Rotation.from_euler("xyz", list(rot_deg), degrees=True).as_matrix()
            np.testing.assert_allclose(R, R_scipy, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
