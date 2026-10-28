"""Collect CPU-only SSPM evidence; implementation success is not quality acceptance.

This tool never starts a renderer, rebuilds a target, rewrites source, or updates
Git. Earlier v2/v3 directories are retained as locations, never promoted into
accepted implementation cases. Only the requested output JSON is written.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def artifact(path, root):
    path = Path(path)
    try:
        name = path.resolve().relative_to(root).as_posix()
    except ValueError:
        name = str(path.resolve())
    result = {"path": name, "exists": path.is_file()}
    if not result["exists"]:
        return result
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    result.update(bytes=after.st_size, sha256=digest.hexdigest(),
                  modifiedUtc=datetime.fromtimestamp(after.st_mtime, timezone.utc).isoformat(),
                  stableDuringHash=(before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns))
    return result


def protected_legacy(path):
    p = Path(path)
    passes = {"SSPM", "RTPM", "PhotonAccelerationStructure", "DenoiseAndShade"}
    return ((p.parent.as_posix() == "Source/HRender/Passes" and p.stem in passes and p.suffix in {".h", ".cpp"}) or
            p.parent.as_posix() in {"Source/HRender/Shaders/SSPM", "Source/HRender/Shaders/RTPM"} or
            p.as_posix() in {"Source/HRender/Shaders/PrepareNRD.cs.slang", "Source/HRender/Shaders/FinalShading.cs.slang"})


def baseline_audit(root):
    folder = root / "build/sspm-optimization/baseline"
    manifest_path = folder / "manifest.json"
    result = {"manifest": artifact(manifest_path, root), "frozenFiles": [], "protectedLegacyFiles": [], "passed": False}
    if not manifest_path.is_file():
        result["error"] = "Missing pre-optimization baseline manifest"
        return result
    manifest = read_json(manifest_path)
    for entry in manifest.get("sourceFiles", []):
        frozen = artifact(folder / "source" / entry["path"], root)
        current = artifact(root / entry["path"], root)
        matches = lambda item: (item.get("sha256") == entry["sha256"] and item.get("bytes") == entry["bytes"] and item.get("stableDuringHash") is True)
        result["frozenFiles"].append({"path": entry["path"], "expectedSha256": entry["sha256"],
                                      "frozen": frozen, "frozenMatchesManifest": matches(frozen)})
        if protected_legacy(entry["path"]):
            result["protectedLegacyFiles"].append({"path": entry["path"], "expectedSha256": entry["sha256"],
                                                   "current": current, "currentMatchesFrozen": matches(current)})
    result["frozenFileCount"] = len(result["frozenFiles"])
    result["protectedLegacyFileCount"] = len(result["protectedLegacyFiles"])
    result["allFrozenCopiesMatch"] = bool(result["frozenFiles"]) and all(x["frozenMatchesManifest"] for x in result["frozenFiles"])
    result["allProtectedLegacyBytesMatch"] = bool(result["protectedLegacyFiles"]) and all(x["currentMatchesFrozen"] for x in result["protectedLegacyFiles"])
    result["expectedCountsMatch"] = result["frozenFileCount"] == 37 and result["protectedLegacyFileCount"] == 18
    result["passed"] = result["allFrozenCopiesMatch"] and result["allProtectedLegacyBytesMatch"] and result["expectedCountsMatch"]
    result["scope"] = "Pre-optimization Falcor 9 HRenderNew baseline, not a new certification of the separate Falcor 5.2 checkout"
    return result


def build_audit(root, config, log):
    runtime = root / "build/windows-vs2022/bin" / config
    result = {"configuration": config, "executable": artifact(runtime / "HRenderNew.exe", root),
              "buildLog": artifact(log, root), "deployment": []}
    text = ""
    if log.is_file():
        data = log.read_bytes()
        text = data.decode("utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig", errors="replace")
    link_lines = [line.strip() for line in text.splitlines() if "HRenderNew.vcxproj ->" in line and "HRenderNew.exe" in line]
    result["linkAndDeploymentObserved"] = bool(link_lines) and "Deploying HRender desktop assets" in text
    result["linkEvidence"] = link_lines[-1:]
    result["compilerErrorObserved"] = bool(re.search(r"fatal error|:\s*error\s+(?:C\d+|LNK\d+|MSB\d+)", text, re.IGNORECASE))
    for source in sorted((root / "Source/HRender/Shaders").rglob("*")):
        if not source.is_file():
            continue
        relative = source.relative_to(root / "Source/HRender/Shaders")
        current = artifact(source, root)
        deployed = artifact(runtime / "shaders/HRender/Shaders" / relative, root)
        result["deployment"].append({"source": current, "deployed": deployed,
                                     "matches": current.get("sha256") == deployed.get("sha256") and deployed.get("stableDuringHash") is True})
    result["deployedShaderCount"] = len(result["deployment"])
    result["allDeployedShadersMatch"] = bool(result["deployment"]) and all(x["matches"] for x in result["deployment"])
    result["artifactChecksPassed"] = (result["executable"].get("stableDuringHash") is True and
                                      result["buildLog"].get("stableDuringHash") is True and
                                      result["linkAndDeploymentObserved"] and not result["compilerErrorObserved"] and result["allDeployedShadersMatch"])
    result["scope"] = "Executable/log/deployed-shader evidence; log records observed linking/deployment, not an independently recorded build exit code"
    return result


def rejected_version(folder):
    return any(re.search(r"(?:^|[-_])v[23](?:$|[-_])", part, re.IGNORECASE) for part in folder.parts)


def current_version_folder(folder):
    return re.search(r"(?:^|[-_])v5(?:$|[-_])", folder.name, re.IGNORECASE) is not None


def benchmark_audit(path, root):
    result = {"artifact": artifact(path, root), "formalPerformanceAcceptance": False,
              "status": "missing_benchmark_validity_evidence"}
    if path.is_file():
        try:
            data = read_json(path)
            result.update(status=data.get("status", "unspecified"),
                          formalPerformanceAcceptance=data.get("formalPerformanceAcceptance") is True,
                          recordedEvidence=data)
        except (ValueError, OSError) as error:
            result.update(status="unreadable_benchmark_validity_evidence", error=str(error))
    result["scope"] = "Formal timing validity is independent of implementation/raw-image correctness; background GPU load invalidates a fair speed comparison"
    return result


def folder_audit(folder, root):
    result = {"folder": str(folder), "summary": artifact(folder / "summary.json", root), "cases": [],
              "implementationPassed": False, "caseEnumerationComplete": False}
    if rejected_version(folder):
        result["error"] = "v2/v3 evidence is preserved but excluded from accepted implementation aggregation"
        return result
    if not current_version_folder(folder):
        result["error"] = "Only v5 folders qualify as current implementation evidence; earlier versions belong to separate analysis artifacts"
        return result
    if not (folder / "summary.json").is_file():
        result["error"] = "Missing summary.json; absence is not a pass"
        return result
    summary = read_json(folder / "summary.json")
    rows = summary.get("cases", {})
    result["summaryImplementationPassed"] = summary.get("passed") is True
    plan_path = folder / "executed-plan.json"
    plan = read_json(plan_path) if plan_path.is_file() else {}
    result["plan"] = artifact(plan_path, root)
    planned = {entry["name"] for entry in plan.get("cases", [])}
    recorded = set(rows)
    result["plannedCaseCount"] = len(planned) if plan else None
    result["recordedCaseCount"] = len(recorded)
    result["missingCases"] = sorted(planned - recorded)
    result["unexpectedCases"] = sorted(recorded - planned) if plan else []
    result["caseEnumerationComplete"] = bool(planned) and planned == recorded
    for name, entry in sorted(rows.items()):
        command = entry.get("command", [])
        exe = Path(command[0]) if command else None
        current_exe = artifact(exe, root) if exe else {"exists": False}
        recorded_sha = entry.get("executableSha256")
        report_path = folder / name / "result.json"
        report = read_json(report_path) if report_path.is_file() else {}
        audit = entry.get("validation", {}).get("audit")
        adaptive = report.get("renderer") == "sspm-adaptive"
        provenance = bool(recorded_sha) and current_exe.get("sha256") == recorded_sha and current_exe.get("stableDuringHash") is True
        passed = entry.get("passed") is True and entry.get("processExitCode") == 0 and report.get("success") is True
        if adaptive:
            passed = passed and isinstance(audit, dict) and audit.get("passed") is True
        result["cases"].append({"name": name, "renderer": report.get("renderer"), "passed": passed,
                                 "recordedExecutableSha256": recorded_sha, "currentExecutableMatches": provenance,
                                 "report": artifact(report_path, root), "reportSuccess": report.get("success"),
                                 "implementationAuditPassed": audit.get("passed") if isinstance(audit, dict) else None,
                                 "error": entry.get("error")})
    result["passedCaseCount"] = sum(entry["passed"] for entry in result["cases"])
    result["failedCaseCount"] = len(result["cases"]) - result["passedCaseCount"]
    result["allExecutableProvenanceMatches"] = bool(result["cases"]) and all(entry["currentExecutableMatches"] for entry in result["cases"])
    preserved = summary.get("legacyPreserved")
    if preserved is not None:
        result["legacyPreservationGatePassed"] = preserved.get("gatePassed") is True
    result["implementationPassed"] = (result["summaryImplementationPassed"] and result["caseEnumerationComplete"] and
                                       bool(result["cases"]) and result["failedCaseCount"] == 0 and
                                       result["allExecutableProvenanceMatches"] and result.get("legacyPreservationGatePassed", True))
    result["scope"] = "Recorded process/raw-kernel/composition contracts only; summary pass does not certify physical calibration or visual quality"
    return result


def analytic_rows(data, location=""):
    rows = []
    if isinstance(data, dict):
        if "highBudgetTargetStatus" in data and data["highBudgetTargetStatus"] != "low-budget-diagnostic":
            rows.append({"jsonLocation": location, "status": data["highBudgetTargetStatus"],
                         "relativeMeanError": data.get("relativeMeanError"),
                         "withinTwoPercentTarget": data.get("withinTwoPercentTarget"),
                         "independentSeedSamples": data.get("independentSeedSamples"),
                         "fullROICoverage": data.get("fullROICoverage")})
        for key, value in data.items():
            rows.extend(analytic_rows(value, f"{location}/{key}"))
    elif isinstance(data, list):
        for index, value in enumerate(data):
            rows.extend(analytic_rows(value, f"{location}/{index}"))
    return rows


def resolve_folder(value, root):
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate.resolve()
    if candidate.parent == Path("."):
        return (root / "build/sspm-optimization" / candidate).resolve()
    return (root / candidate).resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--folder", action="append", help="Accepted v5 prefix, repo-relative folder, or absolute folder; repeatable")
    parser.add_argument("--build-log", action="append", default=[], metavar="CONFIG=PATH", help="Override Release/Debug v5 log paths")
    parser.add_argument("--analysis-file", type=Path, action="append", help="Extra separate analysis JSON; repeatable, root-level *summary*v[45]*.json are always retained")
    parser.add_argument("--benchmark-validity", type=Path, default=Path("docs/optimization/gpu-benchmark-validity.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    store = root / "build/sspm-optimization"
    logs = {config: store / f"build-{config.lower()}-v5.log" for config in ("Release", "Debug")}
    for override in args.build_log:
        if "=" not in override:
            parser.error("--build-log requires CONFIG=PATH")
        config, value = override.split("=", 1)
        if config not in logs:
            parser.error("Build configuration must be Release or Debug")
        logs[config] = Path(value) if Path(value).is_absolute() else root / value
    folders = [resolve_folder(value, root) for value in args.folder] if args.folder else [
        path.parent for path in sorted(store.glob("*/summary.json")) if current_version_folder(path.parent)]
    folders = list(dict.fromkeys(folders))
    source = [artifact(path, root) for path in sorted((root / "Source/HRender").rglob("*")) if path.is_file()]
    builds = [build_audit(root, config, logs[config]) for config in ("Release", "Debug")]
    baseline = baseline_audit(root)
    cases = [folder_audit(folder, root) for folder in folders]
    analyses = sorted(store.glob("*summary*v[45]*.json")) + (args.analysis_file or [])
    analyses = [(path if path.is_absolute() else root / path).resolve() for path in analyses]
    analysis_records, targets = [], []
    for path in dict.fromkeys(analyses):
        record = artifact(path, root)
        record["role"] = "Separate versioned analysis; not current-executable implementation provenance or formal timing acceptance"
        if path.is_file():
            try:
                extracted = analytic_rows(read_json(path))
                record["highBudgetTargets"] = extracted
                targets.extend({"file": record["path"], **row} for row in extracted)
            except (ValueError, OSError) as error:
                record["readError"] = str(error)
        analysis_records.append(record)
    implementation_passed = (bool(source) and all(x.get("stableDuringHash") is True for x in source) and
                             all(x["artifactChecksPassed"] for x in builds) and baseline["passed"] and
                             bool(cases) and all(x["implementationPassed"] for x in cases))
    benchmark_path = args.benchmark_validity if args.benchmark_validity.is_absolute() else root / args.benchmark_validity
    benchmark = benchmark_audit(benchmark_path, root)
    result = {"recordedUtc": datetime.now(timezone.utc).isoformat(), "root": str(root), "gpuStarted": False,
              "scope": "Read-only evidence collection plus this output JSON; no renderer, build, Git mutation, or new image-quality claim",
              "implementationContract": {"passed": implementation_passed,
                  "scope": "Current source/deployment provenance, frozen legacy preservation, selected completed process/raw-kernel/composition cases",
                  "selectedFolderCount": len(cases), "recordedCaseCount": sum(x.get("recordedCaseCount", 0) for x in cases),
                  "allSelectedFoldersComplete": bool(cases) and all(x["caseEnumerationComplete"] for x in cases)},
              "sourceManifest": {"count": len(source), "files": source}, "builds": builds,
              "baselineProtection": baseline, "acceptedFolderEvidence": cases,
              "formalPerformanceAcceptance": benchmark["formalPerformanceAcceptance"], "benchmarkValidity": benchmark,
              "analyticCalibration": {"allRecordedHighBudgetTargetsPassed": bool(targets) and all(row["status"] == "pass" for row in targets),
                  "targets": targets, "analysisArtifacts": analysis_records,
                  "knownOpenIssue": "Recorded v4 default adaptive 1..7 kernel at 1024 with 3M photons showed about +4.73% RGB mean error and failed the predefined 2% target. v5 integer/flux numerical agreement is not a new physical calibration certificate and does not waive this failure.",
                  "scope": "Only recorded analytic target status is collected; absence, insufficient seeds, or implementation agreement is not physical calibration"},
              "qualityAcceptance": {"accepted": False, "status": "Requires explicit image-quality/performance review; no automatic overall acceptance",
                  "scope": "A high-budget reconstruction surrogate is not physical caustic ground truth; visual and temporal acceptance remain separate"},
              "rejectedEvidenceLocations": [{"path": str(path), "role": "Preserved earlier v2/v3 evidence only; excluded from accepted case counts"}
                  for path in sorted(store.iterdir()) if path.is_dir() and rejected_version(path)],
              "previousVersionAnalysisLocations": [{"path": str(path), "role": "v4 source/captures remain versioned diagnostic/physical analysis, not current v5 executable provenance"}
                  for path in sorted(store.iterdir()) if path.is_dir() and re.search(r"(?:^|[-_])v4(?:$|[-_])", path.name)],
              "notAnOverallPass": "implementationContract.passed never implies analyticCalibration, formalPerformanceAcceptance, or qualityAcceptance passed"}
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "implementationContractPassed": implementation_passed,
                      "folders": len(cases), "cases": result["implementationContract"]["recordedCaseCount"],
                      "allRecordedAnalyticTargetsPassed": result["analyticCalibration"]["allRecordedHighBudgetTargetsPassed"],
                      "formalPerformanceAcceptance": result["formalPerformanceAcceptance"], "benchmarkStatus": benchmark["status"],
                      "qualityAccepted": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
