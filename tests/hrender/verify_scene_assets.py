"""Verify portable local asset copies and Python scene syntax, without Falcor.

This check does not prove scene import or rendering; run the application smoke
tests as well. Pass --original only to verify the copied original asset bytes.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2] / "data" / "HRender"
    manifest = json.loads((root / "scene-manifest.json").read_text(encoding="utf-8"))
    syntax = []
    for scene in manifest["scenes"]:
        path = root / scene["path"]
        text = path.read_text(encoding="utf-8-sig")
        ast.parse(text, str(path))
        assert "D:\\Thesis" not in text and "D:/Thesis" not in text, f"Absolute source asset dependency: {path}"
        syntax.append(scene["name"])
    for relative in [
        "textures/probe-normal.png", "scenes/Mug/Krujka-Me.obj", "scenes/Mug/textures/Krujka-Me.png",
        "scenes/caustic-glass/geometry/mesh_00001.ply", "scenes/caustic-glass/geometry/mesh_00002.ply",
        "scenes/pink_room/pink_room.fbx", "scenes/water-caustic/scene-v4.pbrt",
        "scenes/water-caustic/models/Mesh000.ply", "scenes/water-caustic/models/Mesh001.ply",
    ]:
        assert (root / relative).is_file(), f"Missing asset: {relative}"
    copied = 0
    if args.original:
        for source in args.original.rglob("*"):
            if not source.is_file():
                continue
            relative = source.relative_to(args.original)
            target = root / "scenes" / relative
            assert target.is_file(), f"Missing copied original: {relative}"
            if source.suffix.lower() != ".pyscene":
                assert hashlib.sha256(source.read_bytes()).digest() == hashlib.sha256(target.read_bytes()).digest(), f"Asset differs: {relative}"
            copied += 1
    print(json.dumps({"passed": True, "sceneSyntax": syntax, "originalFilesPresent": copied, "scope": "static assets only"}, indent=2))


if __name__ == "__main__":
    main()
