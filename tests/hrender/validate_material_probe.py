"""Validate real GPU readback, rather than just shader compilation.

Usage: python tests/hrender/validate_material_probe.py <probe.json|probe.bin> --mode 0
Binary inputs are six 96-byte records in shader field order; JSON uses the schema
next to this script. The material order is diffuse, glass, normal-mapped.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct

FIELDS = (
    "guideNormalRoughness", "sampleDirectionPdf", "sampleWeightValid",
    "evalSamplePdf", "evalDirectionCos", "materialInfo",
)


def norm(v):
    return math.sqrt(sum(x * x for x in v))


def near(a, b, relative=3e-3, absolute=3e-4):
    return abs(a - b) <= absolute + relative * max(abs(a), abs(b))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def frostbite_expected(wo, albedo, normal=(0, 0, 1), roughness=1):
    """Independent scalar reference for the fixed Frostbite diffuse tests.

    Falcor 9's default is Frostbite diffuse, not Lambert. eta=1 suppresses the
    specular lobe in the pure diffuse fixture. Result includes outgoing cosine.
    """
    wi = [0.2 / math.sqrt(1.05), 0.1 / math.sqrt(1.05), 1 / math.sqrt(1.05)]
    h = [a + b for a, b in zip(wi, wo)]
    length = norm(h)
    h = [x / length for x in h]
    wo_h = dot(wo, h)
    wi_n = dot(wi, normal)
    wo_n = dot(wo, normal)
    fd90 = 0.5 * roughness + 2 * wo_h * wo_h * roughness
    wi_scatter = 1 + (fd90 - 1) * (1 - wi_n) ** 5
    wo_scatter = 1 + (fd90 - 1) * (1 - wo_n) ** 5
    energy = 1 + (1 / 1.51 - 1) * roughness
    return [a * wi_scatter * wo_scatter * energy / math.pi * wo_n for a in albedo]


def normal_mapped_expected(row):
    """Independent reference for the diffuse+GGX fixture at its sampled wo.

    Falcor 9 samples one component and returns its conditional estimator,
    while result.pdf includes all component PDFs. Thus weight*mi.evalPdf is
    not mi.eval for a mixture (StandardBSDF.slang:291-300). Check the selected
    component estimator and the full eval separately, rather than relax error.
    """
    normal = row["guideNormalRoughness"][:3]
    roughness = row["guideNormalRoughness"][3]
    wo = row["sampleDirectionPdf"][:3]
    wi = [0.2 / math.sqrt(1.05), 0.1 / math.sqrt(1.05), 1 / math.sqrt(1.05)]
    albedo = [struct.unpack("<e", struct.pack("<e", x))[0] for x in (0.3, 0.6, 0.9)]
    diffuse_eval = frostbite_expected(wo, albedo, normal, roughness)
    wi_n = dot(wi, normal)
    wo_n = dot(wo, normal)
    diffuse_luminance = dot(albedo, (0.2126, 0.7152, 0.0722))
    selection_fresnel = 0.04 + 0.96 * (1 - wi_n) ** 5
    p_diffuse = diffuse_luminance / (diffuse_luminance + selection_fresnel)
    conditional_pdf = wo_n / math.pi
    selected_weight = [value / (p_diffuse * conditional_pdf) for value in diffuse_eval]

    # Independently evaluate the specular contribution, with correlated Smith
    # masking and Schlick Fresnel, then add the diffuse component above.
    h = [x + y for x, y in zip(wi, wo)]
    h = [x / norm(h) for x in h]
    n_h = dot(normal, h)
    wi_h = dot(wi, h)
    alpha2 = roughness ** 4
    d = alpha2 / (math.pi * (n_h * n_h * (alpha2 - 1) + 1) ** 2)
    lambda_i = 0.5 * (-1 + math.sqrt(1 + alpha2 * (1 - wi_n * wi_n) / (wi_n * wi_n)))
    lambda_o = 0.5 * (-1 + math.sqrt(1 + alpha2 * (1 - wo_n * wo_n) / (wo_n * wo_n)))
    g = 1 / (1 + lambda_i + lambda_o)
    fresnel = 0.04 + 0.96 * max(1 - wi_h, 0) ** 5
    specular_eval = fresnel * d * g / (4 * wi_n)
    return selected_weight, [value + specular_eval for value in diffuse_eval]


def load(path, mode):
    if path.suffix.lower() == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if "materialProbe" in obj:
            obj = next(x for x in obj["materialProbe"]["modes"] if x["mode"] == mode)
            aliases = {"normalRoughness": "guideNormalRoughness", "directionPdf": "sampleDirectionPdf",
                       "weightValid": "sampleWeightValid", "evalPdf": "evalSamplePdf"}
            return [{aliases.get(k, k): v for k, v in row.items()} for row in obj["records"]]
        assert obj["strideBytes"] == 96
        return obj["records"]
    data = path.read_bytes()
    assert len(data) == 6 * 96, f"Expected 576 GPU bytes, got {len(data)}"
    result = []
    for offset in range(0, len(data), 96):
        row = struct.unpack_from("<24f", data, offset)
        result.append({name: list(row[i * 4:i * 4 + 4]) for i, name in enumerate(FIELDS)})
    return result


def validate(records, mode):
    assert len(records) == 6, f"Expected 6 rows, got {len(records)}"
    for i, row in enumerate(records):
        assert all(math.isfinite(x) for name in FIELDS for x in row[name]), f"Nonfinite row {i}"
        assert near(norm(row["guideNormalRoughness"][:3]), 1), f"Guide normal row {i}"
        assert row["sampleWeightValid"][3] in (0, 1), f"Invalid boolean row {i}"
        assert row["sampleDirectionPdf"][3] >= 0, f"Negative sample PDF row {i}"
        assert row["materialInfo"][3] == (3 if mode else 0), f"Policy flag row {i}"
        if row["sampleWeightValid"][3]:
            assert near(norm(row["sampleDirectionPdf"][:3]), 1), f"Direction row {i}"
        # Directional pdf is zero for delta events; do not compare solid-angle
        # identities against those events' sample result.pdf.
        lobe = int(row["materialInfo"][1])
        if mode == 0 and row["sampleWeightValid"][3] and not (lobe & 0x44):
            pdf = row["sampleDirectionPdf"][3]
            assert near(pdf, row["evalSamplePdf"][3]), f"Sample/eval PDF row {i}"
            if i < 2:  # Pure diffuse: conditional and mixture PDFs coincide.
                for weight, value in zip(row["sampleWeightValid"][:3], row["evalSamplePdf"][:3]):
                    assert near(weight * pdf, value), f"pure diffuse f*cos/pdf contract row {i}"
            else:
                assert lobe == 1, f"Fixed-seed mixed fixture selected unexpected lobe: row {i}"
                selected_weight, full_eval = normal_mapped_expected(row)
                for actual, expected in zip(row["sampleWeightValid"][:3], selected_weight):
                    assert near(actual, expected), f"mixed BSDF selected-component estimator row {i}: {actual} vs {expected}"
                for actual, expected in zip(row["evalSamplePdf"][:3], full_eval):
                    assert near(actual, expected), f"mixed BSDF full eval row {i}: {actual} vs {expected}"
        elif mode == 1 and row["sampleWeightValid"][3]:
            # The HRender reference helper explicitly returns eval / its own
            # sampled reference PDF, including its biased straight-through case.
            for weight, value in zip(row["sampleWeightValid"][:3], row["evalSamplePdf"][:3]):
                assert near(weight * row["sampleDirectionPdf"][3], value), f"legacy reference weight row {i}"
    for i, wo in enumerate(([0, 0, 1], [0.8, 0, 0.6])):
        expected = frostbite_expected(wo, [0.64, 0.32, 0.16])
        for actual, reference in zip(records[i]["evalDirectionCos"][:3], expected):
            assert near(actual, reference), f"eval already includes cosine: row {i}: {actual} vs {reference}"
    assert all(row["materialInfo"][2] == 1 for row in records[2:4]), "Glass transmissive property"
    assert any(int(row["materialInfo"][1]) & 0xF0 for row in records[2:4]), "Glass transmission sample absent"
    mapped_normal = records[4]["guideNormalRoughness"][:3]
    assert abs(mapped_normal[0]) > 0.3 and mapped_normal[2] < 0.95, "Normal map did not affect guideNormal"
    if mode == 1:
        minus_v = [-0.2 / math.sqrt(1.05), -0.1 / math.sqrt(1.05), -1 / math.sqrt(1.05)]
        for row in records[2:4]:
            assert all(near(a, b) for a, b in zip(row["sampleDirectionPdf"][:3], minus_v)), "Legacy straight-through direction"
    checks = [
        "finite", "normalized directions and guide normals", "sample validity and pdf",
        "Frostbite eval cosine", "glass transmission", "normal mapping",
    ]
    checks += (["pure diffuse f*cos/pdf", "mixed selected-component estimator", "mixed full Frostbite+GGX eval"]
               if mode == 0 else ["legacy reference weight", "legacy straight-through direction"])
    return {"passed": True, "mode": mode, "records": len(records), "checks": checks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--mode", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    print(json.dumps(validate(load(args.input, args.mode), args.mode), indent=2))
