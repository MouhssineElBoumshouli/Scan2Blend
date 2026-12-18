# PyInstaller recipe. Run through packaging/build.ps1.
# Two programs share one folder: the window, and the worker that does the heavy lifting.
from pathlib import Path

ROOT = Path(SPECPATH).parent
# Not dash, plotly or flask: open3d loads them as it starts.
UNUSED = ["jedi", "IPython", "matplotlib", "pandas", "sklearn", "tkinter", "pytest", "torchvision"]

app = Analysis(
    [str(ROOT / "app" / "desktop.py")],
    pathex=[str(ROOT), str(ROOT / "src")],
    datas=[
        (str(ROOT / "app" / "static"), "app/static"),
        (str(ROOT / "blender_scripts" / "*.py"), "blender_scripts"),
        (str(ROOT / "outputs" / "trained_checkpoints" / "voxel_3d" / "best.pt"), "outputs/trained_checkpoints/voxel_3d"),
        (str(ROOT / ".build" / "samples"), "samples"),
    ],
    hiddenimports=["scan2blend.blender_compiler"],
    excludes=[*UNUSED, "torch", "open3d", "scipy"],
)
worker = Analysis(
    [str(ROOT / "scripts" / "edit_real_scan.py")],
    pathex=[str(ROOT / "src")],
    excludes=[*UNUSED, "webview"],
)

icon = str(ROOT / "packaging" / "icon.ico")
COLLECT(
    EXE(PYZ(app.pure), app.scripts, exclude_binaries=True, name="Scan2Blend", icon=icon, console=False),
    app.binaries,
    app.datas,
    EXE(
        PYZ(worker.pure), worker.scripts, [("u", None, "OPTION")],
        exclude_binaries=True, name="scan2blend-worker", icon=icon, console=True,
    ),
    worker.binaries,
    worker.datas,
    name="Scan2Blend",
)
