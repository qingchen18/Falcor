"""Load all copied HRender scenes in a real Falcor 9 device.

Run with the selected Falcor build's Python and PYTHONPATH=<bin>/python.
The caller chooses the actual build; record that executable in the test log.
"""
import json
from pathlib import Path
import sys

from falcor import Testbed, DeviceType

root = Path(__file__).resolve().parents[2] / "data" / "HRender"
manifest = json.loads((root / "scene-manifest.json").read_text(encoding="utf-8"))
app = Testbed(width=64, height=64, create_window=False, device_type=DeviceType.D3D12)
results = []
for entry in manifest["scenes"]:
    app.load_scene(str(root / entry["path"]))
    app.frame()
    result = {"scene": entry["name"], "path": entry["path"], "loaded": app.scene is not None}
    result["materials"] = [material.name for material in app.scene.materials]
    result["lights"] = len(app.scene.lights)
    results.append(result)
    print(json.dumps(result), flush=True)
print(json.dumps({"passed": all(x["loaded"] for x in results), "python": sys.executable, "scenes": results}, indent=2))
