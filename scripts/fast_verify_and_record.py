"""Unified Single-Process Fast Verification & Showcase Video Suite for HRenderNew.

Why this exists:
  Previously, running 8 verification jobs + 5 video shots spawned 13 separate `HRenderNew.exe` processes,
  re-parsing Falcor/Slang modules ~400 times and reloading 3M-triangle Bistro scenes 9 times (~12-40 min).
  By grouping all verification and video streaming jobs by scene inside ONE single `HRenderNew.exe --batch-jobs`
  process (backed by `ProgramManager`'s `ProgramPool` + `slang::ISession` cache + zero-reload camera resets
  + lightweight `--screenshot-out` PNG export), the entire verification + 1080p30 video pipeline runs in ~1 minute.

Modes:
  - `--mode quick`  : Fast inner-loop smoke verification (WaterBox steady/black-face + Bistro Interior FPS & moving flicker).
  - `--mode verify` : Complete quantitative verification across WaterBox, Bistro Interior Wine, and Bistro Exterior (FPS, flicker, PSNR).
  - `--mode full`   : Complete quantitative verification + 5-shot 1080p30 H.264 MP4 showcase video + 3x2 storyboard in ONE single process.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from record_showcase_video import (
    DEFAULT_RUNTIME,
    ROOT,
    RoiHudCache,
    ShotSpec,
    build_default_shots,
    consume_shot_pipe_to_encoder,
    create_inbound_pipe,
    kernel32,
    save_storyboard_grid,
    shot_to_batch_job,
)

BISTRO_INT = Path(r"D:\Project\Thesis\Unused Scenes\Bistro\BistroInterior_Wine.pyscene")
BISTRO_EXT = Path(r"D:\Project\Thesis\Unused Scenes\Bistro\BistroExterior.pyscene")
WATER_PHYS = ROOT / r"data\HRender\scenes\water-caustic\waterCausticPhysical.pyscene"


def compute_psnr_png(cand_png: Path, gt_png: Path) -> float:
    a = np.asarray(Image.open(cand_png).convert("RGB"), dtype=np.float64)
    b = np.asarray(Image.open(gt_png).convert("RGB"), dtype=np.float64)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def summarize_perf_report(rep_path: Path, stat_slice: slice, move_slice: slice) -> dict[str, Any]:
    d = json.loads(rep_path.read_text(encoding="utf-8"))
    perf = d["performance"]
    tf = perf["timingFrames"]
    su = perf["sceneUpdateTimingFrames"]
    ai = perf["appFrameIntervals"]
    st = perf["sspmStages"]

    res: dict[str, Any] = {}
    for phase, sl in [("stationary", stat_slice), ("moving", move_slice)]:
        tf_s, su_s, ai_s, st_s = tf[sl], su[sl], ai[sl], st[sl]
        if not tf_s:
            continue
        p_ms = float(np.median([x["pipelineGpuMs"] for x in tf_s]))
        vb_ms = float(np.median([x["passes"][0]["gpuMs"] for x in tf_s]))
        ss_ms = float(np.median([x["passes"][1]["gpuMs"] for x in tf_s]))
        su_ms = float(np.median([x["sceneUpdateGpuMs"] for x in su_s])) if su_s else 0.0
        app_ms = float(np.median([x["appFrameMs"] for x in ai_s])) if ai_s else (p_ms + su_ms)
        tot_gpu = p_ms + su_ms
        keys = ["receiverCoverageMs", "traceDepositMs", "densityMs", "pureScreenGiMs", "directLightingMs", "temporalMs", "projectionMs"]
        sub = {k: round(float(np.median([x.get(k, 0.0) for x in st_s])), 2) for k in keys}
        res[phase] = {
            "appFrameMs": round(app_ms, 2),
            "appFps": round(1000.0 / max(app_ms, 1e-3), 1),
            "totalGpuMs": round(tot_gpu, 2),
            "gpuFps": round(1000.0 / max(tot_gpu, 1e-3), 1),
            "sceneUpdateMs": round(su_ms, 2),
            "vbufferMs": round(vb_ms, 2),
            "sspmMs": round(ss_ms, 2),
            "substages": sub,
        }
    return res


def evaluate_flicker_raw(raw_path: Path, n_frames: int) -> dict[str, Any]:
    arr = np.fromfile(raw_path, dtype=np.uint8).reshape((n_frames, 1080, 1920, 4))[..., [2, 1, 0]].astype(np.float32)
    out: dict[str, Any] = {}
    for roi_name, (x0, x1, y0, y1) in [
        ("user_red_box", (1001, 1232, 791, 992)),
        ("full_screen", (0, 1920, 0, 1080)),
    ]:
        sub = arr[:, y0:y1, x0:x1, :]
        lum = 0.2126 * sub[..., 0] + 0.7152 * sub[..., 1] + 0.0722 * sub[..., 2]
        osc = np.abs(lum[1:-1] - 0.5 * (lum[:-2] + lum[2:]))
        m_osc = osc.mean(axis=0)
        out[roi_name] = {
            "meanOsc": round(float(m_osc.mean()), 3),
            "p95Osc": round(float(np.percentile(m_osc, 95)), 3),
            "p99Osc": round(float(np.percentile(m_osc, 99)), 3),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified Single-Process Fast Verification & Showcase Video Suite.")
    ap.add_argument("--mode", choices=("quick", "verify", "full"), default="verify")
    ap.add_argument("--out-dir", type=Path, required=True, help="Directory for reports, screenshots, and summary JSON.")
    ap.add_argument("--keep-raw", action="store_true", help="Retain raw verification frames in a new subdirectory for debugging.")
    ap.add_argument("--gt-root", type=Path, default=None, help="Optional directory holding bistro_wine/pathtracer_gt/desktop-preview.png.")
    ap.add_argument("--out-mp4", type=Path, default=None, help="Output MP4 path (required when --mode full).")
    ap.add_argument("--copy-mp4", type=Path, default=None, help="Optional local copy MP4 path.")
    ap.add_argument("--out-storyboard", type=Path, default=None, help="Optional 3x2 storyboard PNG path.")
    ap.add_argument("--psnr-int", type=float, default=18.90)
    ap.add_argument("--psnr-ext", type=float, default=20.83)
    ap.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME)
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "full" and args.out_mp4 is None:
        ap.error("--mode full requires --out-mp4")

    # Only this run owns the frame directory, even when reusing an output path.
    if args.keep_raw:
        raw_dir = Path(tempfile.mkdtemp(prefix="frames-", dir=out_dir))
        print(f"[FastSuite] Retaining raw frames in {raw_dir}", flush=True)
        run_suite(args, out_dir, raw_dir)
    else:
        with tempfile.TemporaryDirectory(prefix=".hrender-frames-", dir=out_dir) as tmp:
            run_suite(args, out_dir, Path(tmp))


def run_suite(args: argparse.Namespace, out_dir: Path, raw_dir: Path) -> None:
    t_start = time.perf_counter()
    exe_path = args.runtime_dir / "HRenderNew.exe"
    enc_path = args.runtime_dir / "HRenderEncodeMp4.exe"

    want_video = args.mode == "full"

    shots: list[ShotSpec] = build_default_shots(None, "full", args.psnr_int, args.psnr_ext) if want_video else []
    tag_seed = f"{os.getpid()}_{int(time.time() * 1000) & 0xFFFFFF}"
    shot_pipes: dict[str, tuple[ShotSpec, str, int]] = {}
    ordered_video_shots: list[tuple[ShotSpec, int]] = []
    for idx, sh in enumerate(shots):
        pname = rf"\\.\pipe\hrender_suite_{tag_seed}_{idx}"
        hp = create_inbound_pipe(pname)
        shot_pipes[sh.name] = (sh, pname, hp)
        ordered_video_shots.append((sh, hp))

    wb_raw = raw_dir / "waterbox_steady.bgra"
    rep_int_650 = out_dir / "bistro_int_650k_perf.json"
    rep_int_300 = out_dir / "bistro_int_300k_perf.json"
    int_flicker_raw = raw_dir / "bistro_int_moving.bgra"
    int_rot_stop_raw = raw_dir / "bistro_int_rot_stop.bgra"
    int_conv_png = out_dir / "bistro_int_converged.png"
    rep_ext_650 = out_dir / "bistro_ext_650k_perf.json"
    rep_ext_300 = out_dir / "bistro_ext_300k_perf.json"
    ext_conv_png = out_dir / "bistro_ext_converged.png"

    jobs: list[dict[str, Any]] = []

    # Scene Group 1: WaterBox (loaded ONCE; static regression runs BEFORE Shot 2 dynamic vertex deformation!)
    jobs.append({
        "name": "verify_waterbox_steady_lock",
        "renderer": "sspm-gi",
        "scene": str(WATER_PHYS),
        "cutawayCamera": True,
        "cameraStepX": 0.02,
        "cameraMotionStart": 2,
        "cameraMotionEnd": 8,
        "frames": 32,
        "videoRawOut": str(wb_raw),
        "videoStartFrame": 8,
        "videoEndFrame": 32,
    })
    if want_video:
        for sname in ("shot1_waterbox_move_stop", "shot2_waterbox_dynamic"):
            sh, pname, _ = shot_pipes[sname]
            jobs.append(shot_to_batch_job(sh, pname))

    # Scene Group 2: Bistro Interior Wine (loaded ONCE for FPS + flicker + converged PSNR + Video Shot 3!)
    jobs.append({
        "name": "verify_bistro_int_650k_perf",
        "renderer": "sspm-gi",
        "scene": str(BISTRO_INT),
        "frames": 30,
        "profileGpu": True,
        "cameraOffsetZ": -0.15,
        "cameraStepZ": 0.00400,
        "cameraStepX": 0.00240,
        "cameraMotionStart": 15,
        "cameraMotionEnd": 30,
        "report": str(rep_int_650),
    })
    if args.mode in ("verify", "full"):
        jobs.append({
            "name": "verify_bistro_int_300k_perf",
            "renderer": "sspm-gi",
            "scene": str(BISTRO_INT),
            "photonCount": 300000,
            "giRisCandidates": 4,
            "frames": 30,
            "profileGpu": True,
            "cameraOffsetZ": -0.15,
            "cameraStepZ": 0.00400,
            "cameraStepX": 0.00240,
            "cameraMotionStart": 15,
            "cameraMotionEnd": 30,
            "report": str(rep_int_300),
        })
    jobs.append({
        "name": "verify_bistro_int_moving_flicker",
        "renderer": "sspm-gi",
        "scene": str(BISTRO_INT),
        "frames": 54,
        "cameraOffsetZ": -0.15,
        "cameraStepZ": 0.00400,
        "cameraStepX": 0.00240,
        "cameraMotionStart": 15,
        "cameraMotionEnd": 54,
        "videoRawOut": str(int_flicker_raw),
        "videoStartFrame": 25,
        "videoEndFrame": 54,
    })
    jobs.append({
        "name": "verify_bistro_int_rot_edge_and_stop",
        "renderer": "sspm-gi",
        "scene": str(BISTRO_INT),
        "frames": 36,
        "cameraOffsetZ": -0.15,
        "cameraStepYaw": 0.0160,
        "cameraMotionStart": 5,
        "cameraMotionEnd": 24,
        "videoRawOut": str(int_rot_stop_raw),
        "videoStartFrame": 10,
        "videoEndFrame": 36,
    })
    if args.mode in ("verify", "full"):
        jobs.append({
            "name": "verify_bistro_int_converged_psnr",
            "renderer": "sspm-gi",
            "scene": str(BISTRO_INT),
            "tonemap": True,
            "frames": 20,
            "screenshotOut": str(int_conv_png),
        })
    if want_video:
        sh, pname, _ = shot_pipes["shot3_bistro_wine_glasses"]
        jobs.append(shot_to_batch_job(sh, pname))

    # Scene Group 3: Bistro Exterior (loaded ONCE for FPS + converged PSNR + Video Shot 4!)
    if args.mode in ("verify", "full") and BISTRO_EXT.exists():
        jobs.append({
            "name": "verify_bistro_ext_650k_perf",
            "renderer": "sspm-gi",
            "scene": str(BISTRO_EXT),
            "frames": 30,
            "profileGpu": True,
            "cameraStepX": -0.01337,
            "cameraStepZ": 0.03974,
            "cameraMotionStart": 15,
            "cameraMotionEnd": 30,
            "report": str(rep_ext_650),
        })
        jobs.append({
            "name": "verify_bistro_ext_300k_perf",
            "renderer": "sspm-gi",
            "scene": str(BISTRO_EXT),
            "photonCount": 300000,
            "giRisCandidates": 4,
            "frames": 30,
            "profileGpu": True,
            "cameraStepX": -0.01337,
            "cameraStepZ": 0.03974,
            "cameraMotionStart": 15,
            "cameraMotionEnd": 30,
            "report": str(rep_ext_300),
        })
        jobs.append({
            "name": "verify_bistro_ext_converged_psnr",
            "renderer": "sspm-gi",
            "scene": str(BISTRO_EXT),
            "tonemap": True,
            "frames": 20,
            "screenshotOut": str(ext_conv_png),
        })
    if want_video:
        sh, pname, _ = shot_pipes["shot4_bistro_exterior_street"]
        jobs.append(shot_to_batch_job(sh, pname))
        sh5, pname5, _ = shot_pipes["shot5_courtyard_pool"]
        jobs.append(shot_to_batch_job(sh5, pname5))

    jobs_path = out_dir / "batch_jobs.json"
    jobs_path.write_text(json.dumps(jobs, indent=2, ensure_ascii=False), encoding="utf-8")

    enc_proc = None
    if want_video:
        assert args.out_mp4 is not None
        args.out_mp4.resolve().parent.mkdir(parents=True, exist_ok=True)
        enc_proc = subprocess.Popen(
            [str(enc_path), str(args.out_mp4.resolve()), "1920", "1080", "30", "-", "24"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=32 * 1024 * 1024,
        )

    cmd = [
        str(exe_path),
        "--headless",
        "--no-nrd",
        "--width", "1920",
        "--height", "1080",
        "--seed", "1337",
        "--renderer", "sspm-gi",
        "--batch-jobs", str(jobs_path),
    ]
    print(f"[FastSuite] Running {len(jobs)} jobs ({args.mode} mode) in ONE single HRenderNew.exe process...", flush=True)
    ren_proc = subprocess.Popen(cmd, cwd=exe_path.parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    ren_logs: list[str] = []
    def _stream_ren_logs():
        if not ren_proc.stdout:
            return
        for raw_line in iter(ren_proc.stdout.readline, b""):
            line = raw_line.decode("utf-8", errors="replace").rstrip()
            ren_logs.append(line)
            if "[BatchJob]" in line or "(Error)" in line:
                print(f"  {line}", flush=True)
    log_th = threading.Thread(target=_stream_ren_logs, daemon=True)
    log_th.start()

    tiles: list[Image.Image] = []
    consumed = 0
    try:
        if want_video and enc_proc is not None and enc_proc.stdin is not None:
            hud_cache = RoiHudCache()
            for idx, (sh, hp) in enumerate(ordered_video_shots):
                consumed = idx + 1
                _, st_imgs = consume_shot_pipe_to_encoder(sh, hp, enc_proc.stdin, hud_cache, 1920, 1080)
                tiles.extend(st_imgs)
            enc_proc.stdin.close()
            enc_proc.stdin = None
            enc_out = enc_proc.stdout.read().decode("utf-8", errors="replace") if enc_proc.stdout else ""
            rc_enc = enc_proc.wait(timeout=60)
            if rc_enc != 0:
                raise RuntimeError(f"HRenderEncodeMp4 failed ({rc_enc}):\n{enc_out}")

        rc_ren = ren_proc.wait(timeout=300)
        log_th.join(timeout=10)
        (out_dir / "batch_run.log").write_text("\n".join(ren_logs), encoding="utf-8")
        if rc_ren != 0:
            raise RuntimeError(f"HRenderNew batch failed ({rc_ren}):\n" + "\n".join(ren_logs[-40:]))
    finally:
        if ren_proc.poll() is None:
            ren_proc.kill()
            ren_proc.wait()  # Release the raw frame files before cleanup on Windows.
        for rem in range(consumed, len(ordered_video_shots)):
            kernel32.CloseHandle(ordered_video_shots[rem][1])
        if enc_proc is not None:
            if enc_proc.stdin is not None:
                enc_proc.stdin.close()
            if enc_proc.poll() is None:
                enc_proc.kill()

    if want_video and args.out_mp4 is not None:
        if args.copy_mp4 is not None:
            args.copy_mp4.resolve().parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(args.out_mp4.resolve(), args.copy_mp4.resolve())
        if args.out_storyboard is not None and tiles:
            save_storyboard_grid(tiles, args.out_storyboard.resolve())

    # Summarize all verification metrics
    summary: dict[str, Any] = {"mode": args.mode}
    wb_frames = np.fromfile(wb_raw, dtype=np.uint8).reshape((25, 1080, 1920, 4))[..., [2, 1, 0]].astype(np.float64)
    # wb_frames[0] is frame 8 (last moving frame); wb_frames[1] is frame 9 (first stopped frame); wb_frames[-1] is frame 32
    rms_stop_transition = float(np.sqrt(np.mean((wb_frames[0] - wb_frames[-1]) ** 2)))
    rms_steady = float(np.sqrt(np.mean((wb_frames[1] - wb_frames[-1]) ** 2)))
    water_band = wb_frames[-1, 215:305, 580:1340, :]
    water_lum = 0.2126 * water_band[..., 0] + 0.7152 * water_band[..., 1] + 0.0722 * water_band[..., 2]
    summary["waterbox"] = {
        "lastMovingToSteadyRms_255": round(rms_stop_transition, 6),
        "steadyLockRms_255": round(rms_steady, 6),
        "waterBandBlackFraction": round(float(np.mean(water_lum < 3.0)), 6),
        "waterBandMeanLum": round(float(water_lum.mean()), 2),
    }

    summary["bistro_int_650k"] = summarize_perf_report(rep_int_650, slice(4, 13), slice(16, None))
    if rep_int_300.exists():
        summary["bistro_int_300k"] = summarize_perf_report(rep_int_300, slice(4, 13), slice(16, None))
    if rep_ext_650.exists():
        summary["bistro_ext_650k"] = summarize_perf_report(rep_ext_650, slice(4, 13), slice(16, None))
    if rep_ext_300.exists():
        summary["bistro_ext_300k"] = summarize_perf_report(rep_ext_300, slice(4, 13), slice(16, None))

    summary["flicker_bistro_int"] = evaluate_flicker_raw(int_flicker_raw, 30)

    if int_rot_stop_raw.exists():
        # Frames 10..36 (27 frames): frames 10..24 are rotating (+0.016 rad/frame -> right 24px incoming strip),
        # frame 24 (index 14) is last rotating frame, frame 25 (index 15) is 1st stopped frame, frame 36 (index 26) is steady stopped frame
        rs = np.fromfile(int_rot_stop_raw, dtype=np.uint8).reshape((27, 1080, 1920, 4))[..., [2, 1, 0]].astype(np.float64)
        rot_seq = rs[:15]  # frames 10..24
        rot_lum = 0.2126 * rot_seq[..., 0] + 0.7152 * rot_seq[..., 1] + 0.0722 * rot_seq[..., 2]
        # Incoming right border strip (x = 1896..1920) vs adjacent interior reference strip (x = 1832..1856)
        edge_strip = rot_lum[:, 120:960, 1896:1920]
        inner_strip = rot_lum[:, 120:960, 1832:1856]
        all_lum = 0.2126 * rs[..., 0] + 0.7152 * rs[..., 1] + 0.0722 * rs[..., 2]
        bistro_stop_rms_last_move = float(np.sqrt(np.mean((rs[14] - rs[26]) ** 2)))
        bistro_stop_rms_first_stop = float(np.sqrt(np.mean((rs[15] - rs[26]) ** 2)))
        bistro_stop_rms_locked = float(np.sqrt(np.mean((rs[21] - rs[26]) ** 2)))
        post_stop_lum_delta = float(abs(all_lum[14].mean() - all_lum[26].mean()))
        summary["rotation_edge_and_stop_bistro_int"] = {
            "incomingEdgeBlackFrac_lt2": round(float(np.mean(edge_strip < 2.0)), 6),
            "interiorRefBlackFrac_lt2": round(float(np.mean(inner_strip < 2.0)), 6),
            "incomingEdgeMeanLum": round(float(edge_strip.mean()), 2),
            "interiorRefMeanLum": round(float(inner_strip.mean()), 2),
            "postStopMeanLumDelta_255": round(post_stop_lum_delta, 4),
            "lastMovingToStoppedRms_255": round(bistro_stop_rms_last_move, 6),
            "firstStopToSteadyRms_255": round(bistro_stop_rms_first_stop, 6),
            "stoppedAfter5FramesLockRms_255": round(bistro_stop_rms_locked, 6),
        }

    if args.gt_root is not None:
        psnrs: dict[str, float] = {}
        gt_int = args.gt_root / "bistro_wine/pathtracer_gt/desktop-preview.png"
        gt_ext = args.gt_root / "bistro_exterior/pathtracer_gt/desktop-preview.png"
        if int_conv_png.exists() and gt_int.exists():
            psnrs["bistro_wine_db"] = round(compute_psnr_png(int_conv_png, gt_int), 2)
        if ext_conv_png.exists() and gt_ext.exists():
            psnrs["bistro_exterior_db"] = round(compute_psnr_png(ext_conv_png, gt_ext), 2)
        summary["psnr_vs_gt"] = psnrs

    elapsed = round(time.perf_counter() - t_start, 2)
    summary["totalWallClockSeconds"] = elapsed
    out_json = out_dir / "fast_verification_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[FastSuite Complete] {len(jobs)} jobs finished in {elapsed:.2f}s total -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
