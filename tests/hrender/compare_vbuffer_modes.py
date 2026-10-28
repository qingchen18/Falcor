"""Describe native/legacy raw differences without treating equality as a gate."""
from array import array
import argparse
import json
import math
from pathlib import Path


def read_float(path):
    values = array("f")
    values.frombytes(path.read_bytes())
    assert all(math.isfinite(value) for value in values), f"Nonfinite {path}"
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("native", type=Path)
    parser.add_argument("legacy", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    native = json.loads((args.native / "result.json").read_text(encoding="utf-8-sig"))
    legacy = json.loads((args.legacy / "result.json").read_text(encoding="utf-8-sig"))
    assert native["samplingMode"] == 0 and legacy["samplingMode"] == 1
    assert (native["width"], native["height"]) == (legacy["width"], legacy["height"])
    position_n = read_float(args.native / "gPosW.bin")
    position_l = read_float(args.legacy / "gPosW.bin")
    pixels = native["width"] * native["height"]
    assert len(position_n) == len(position_l) == pixels * 4
    mask_n = [position_n[i * 4 + 3] > 0 for i in range(pixels)]
    mask_l = [position_l[i * 4 + 3] > 0 for i in range(pixels)]
    common = [i for i in range(pixels) if mask_n[i] and mask_l[i]]
    differences = {}
    for name in ("gPosW", "gThp", "gNormalWRoughnessMaterialID", "gPathInfo"):
        a = read_float(args.native / (name + ".bin"))
        b = read_float(args.legacy / (name + ".bin"))
        delta = [abs(a[pixel * 4 + component] - b[pixel * 4 + component]) for pixel in common for component in range(3)]
        differences[name] = {"commonHitRgbRmse": math.sqrt(sum(x * x for x in delta) / max(len(delta), 1)),
                             "commonHitRgbMaxAbsolute": max(delta, default=0)}
    output = {"purpose": "Measured policy differences, not a parity requirement", "nativeMode": 0, "legacyMode": 1,
              "width": native["width"], "height": native["height"], "commonHitPixels": len(common),
              "hitMaskDifferencePixels": sum(a != b for a, b in zip(mask_n, mask_l)),
              "nativeStatistics": native["vbuffer"], "legacyStatistics": legacy["vbuffer"],
              "nativeMinusLegacyStatistics": {key: native["vbuffer"][key] - legacy["vbuffer"][key] for key in native["vbuffer"]},
              "rawDifferences": differences}
    text = json.dumps(output, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
