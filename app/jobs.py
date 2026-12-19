"""Pure rules of the app: what may be uploaded, what it is called, how far along it is."""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import PurePosixPath

import numpy as np

SCAN_TYPES = (".glb",)
MAX_SCAN_BYTES = 300 * 1024 * 1024
VIEWER_POINTS = 14_000
STEPS = ["Reading the scan", "Finding the object and running the CNN", "Building the Blender file"]


class BadScan(ValueError):
    """The upload cannot be used. The message is shown to the user."""


def job_name(filename: str, taken: set[str]) -> str:
    """A short folder-safe name that does not collide with an existing result."""
    stem = PurePosixPath(filename.replace("\\", "/")).stem
    base = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")[:40] or "scan"
    name, number = base, 2
    while name in taken:
        name, number = f"{base}-{number}", number + 1
    return name


def is_untouched_old_sample(made: float, saved: float, shipped: float) -> bool:
    """Times: the copy's finish, the last save of its Blender file, the finish of the newly shipped one.

    Saving in Blender moves `saved` past `made`; that work must never be replaced. The minute of
    margin is there because building the installer writes these files in any order.
    """
    return saved <= made + 60 and made < shipped


def clean_title(text: str) -> str:
    return " ".join(text.split())[:60]


def title_from_filename(filename: str) -> str:
    stem = PurePosixPath(filename.replace("\\", "/")).stem
    title = clean_title(re.sub(r"[-_]+", " ", stem))
    return title[:1].upper() + title[1:] or "Scan"


def _unzip_scan(data: bytes) -> tuple[str, bytes]:
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise BadScan("This .zip file is damaged. Export the scan again.") from None
    with archive:
        scans = [i for i in archive.infolist() if PurePosixPath(i.filename.lower()).suffix in SCAN_TYPES]
        if len(scans) != 1:
            raise BadScan(f"The .zip must hold exactly one scan; this one holds {len(scans)}.")
        if scans[0].file_size > MAX_SCAN_BYTES:
            raise BadScan("This scan is too big (over 300 MB).")
        return PurePosixPath(scans[0].filename.lower()).suffix, archive.read(scans[0])


def read_upload(filename: str, data: bytes) -> tuple[str, bytes]:
    """Return (extension, scan bytes), unpacking the .zip that phones often send."""
    suffix = PurePosixPath(filename.lower()).suffix
    if suffix == ".zip":
        suffix, data = _unzip_scan(data)
    if suffix not in SCAN_TYPES:
        raise BadScan("Use a .glb scan, or a .zip with one inside.")
    if suffix == ".glb" and data[:4] != b"glTF":
        raise BadScan("This .glb file is damaged. Export the scan again.")
    return suffix, data


def current_step(log: str) -> int:
    """Index into STEPS of what is happening now; len(STEPS) once finished."""
    if "Done! isolate=" in log:
        return 3
    if "[edit_real_scan] CNN labeled" in log:
        return 2
    if "[edit_real_scan] Object:" in log:
        return 1
    return 0


def viewer_points(labels: dict[str, np.ndarray]) -> dict[str, list]:
    """Thin the labelled points for the browser and turn Blender's Z-up into Y-up."""
    points = labels["fg_pts"]
    keep = np.arange(len(points))
    if len(points) > VIEWER_POINTS:
        keep = np.random.default_rng(0).choice(len(points), VIEWER_POINTS, replace=False)
    p = points[keep]
    y_up = np.column_stack([p[:, 0], p[:, 2], -p[:, 1]])
    return {
        "points": y_up.astype(np.float64).round(5).ravel().tolist(),
        "regions": labels["fg_region"][keep].tolist(),
        "shapes": labels["fg_prim"][keep].tolist(),
    }
