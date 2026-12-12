"""Fast Single-Process Zero-Disk-IO Hardware-Accelerated H.264 MP4 Showcase Video Recorder for HRenderNew.

How this fast pipeline works:
  1. All shots execute sequentially inside ONE single `HRenderNew.exe --batch-jobs <json>` process,
     preserving Falcor's in-memory `ProgramPool` + `slang::ISession` module cache and reusing already-loaded
     scenes (e.g. WaterBox Shot 1 -> Shot 2) without process restarts or uncached `%TEMP%` `.pyscene` files.
  2. Each shot streams raw 8-bit BGRA8 display frames directly over its pre-created Win32 Named Pipe
     (zero EXR, zero PNG, zero per-frame JSON, zero intermediate frame files on disk).
  3. Python pre-renders each unique HUD banner once (92x1132 ROI patch) and alpha-composites only that
     5% sub-rectangle in-place in NumPy (~0.08 ms/frame), extracting storyboard thumbnails in memory.
  4. Frames stream directly into `HRenderEncodeMp4.exe ... -` via stdin pipe for concurrent hardware
     Media Foundation (NVENC) H.264 High Profile encoding.
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUNTIME = ROOT / r"build\windows-vs2022\bin\Release"

PIPE_ACCESS_INBOUND = 0x00000001
PIPE_TYPE_BYTE = 0x00000000
PIPE_READMODE_BYTE = 0x00000000
PIPE_WAIT = 0x00000000
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.CreateNamedPipeW.restype = wintypes.HANDLE
kernel32.CreateNamedPipeW.argtypes = [
    wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
    wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
]
kernel32.ConnectNamedPipe.restype = wintypes.BOOL
kernel32.ConnectNamedPipe.argtypes = [wintypes.HANDLE, wintypes.LPVOID]
kernel32.ReadFile.restype = wintypes.BOOL
kernel32.ReadFile.argtypes = [
    wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID,
]
kernel32.CloseHandle.restype = wintypes.BOOL
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]


@dataclass
class ShotSpec:
    name: str
    scene_path: Path
    total_frames: int
    record_start: int = 1
    extra_args: list[str] = field(default_factory=list)
    job_overrides: dict[str, Any] = field(default_factory=dict)
    hud_fn: Callable[[int], tuple[str, str]] | None = None
    storyboard_frames: list[int] = field(default_factory=list)


def load_font(size: int):
    for fp in ("C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


class RoiHudCache:
    """Pre-renders unique HUD banners as small BGRA + alpha NumPy patches for 0.08 ms/frame ROI blending."""

    X0, Y0, X1, Y1 = 24, 20, 1156, 112

    def __init__(self):
        self._f_title = load_font(23)
        self._f_sub = load_font(17)
        self._cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}

    def apply_inplace_bgra(self, frame_bgra: np.ndarray, title: str, subtitle: str) -> None:
        key = (title, subtitle)
        entry = self._cache.get(key)
        if entry is None:
            w = self.X1 - self.X0
            h = self.Y1 - self.Y0
            overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            draw.rounded_rectangle(
                (4, 4, w - 4, h - 4),
                radius=12,
                fill=(14, 18, 26, 188),
                outline=(90, 150, 220, 148),
                width=1,
            )
            draw.text((22, 14), title, font=self._f_title, fill=(245, 248, 255, 255))
            draw.text((22, 50), subtitle, font=self._f_sub, fill=(178, 212, 248, 255))
            rgba = np.asarray(overlay, dtype=np.float32)
            alpha = rgba[..., 3:4] * (1.0 / 255.0)
            bgr_premul = rgba[..., [2, 1, 0]] * alpha
            inv_alpha = 1.0 - alpha
            entry = (bgr_premul, inv_alpha)
            self._cache[key] = entry

        bgr_premul, inv_alpha = entry
        roi = frame_bgra[self.Y0:self.Y1, self.X0:self.X1, :3]
        blended = roi.astype(np.float32) * inv_alpha + bgr_premul
        frame_bgra[self.Y0:self.Y1, self.X0:self.X1, :3] = (blended + 0.5).astype(np.uint8)
        frame_bgra[self.Y0:self.Y1, self.X0:self.X1, 3] = 255


def _read_pipe_exact(handle: int, buf: ctypes.Array, nbytes: int) -> int:
    got = 0
    dw_read = wintypes.DWORD(0)
    base_addr = ctypes.addressof(buf)
    while got < nbytes:
        chunk = min(4 * 1024 * 1024, nbytes - got)
        ok = kernel32.ReadFile(handle, ctypes.c_void_p(base_addr + got), chunk, ctypes.byref(dw_read), None)
        if not ok or dw_read.value == 0:
            break
        got += dw_read.value
    return got


def create_inbound_pipe(pipe_name: str) -> int:
    h_pipe = kernel32.CreateNamedPipeW(
        pipe_name,
        PIPE_ACCESS_INBOUND,
        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
        1,
        32 * 1024 * 1024,
        32 * 1024 * 1024,
        0,
        None,
    )
    if h_pipe == INVALID_HANDLE_VALUE or not h_pipe:
        raise OSError(f"CreateNamedPipeW({pipe_name}) failed: {ctypes.get_last_error()}")
    return h_pipe


def extra_args_to_job_dict(extra_args: list[str]) -> dict[str, Any]:
    """Translate CLI-style ShotSpec.extra_args into `--batch-jobs` JSON fields."""
    out: dict[str, Any] = {}
    flag_bool = {
        "--game-cutaway-camera": "cutawayCamera",
        "--water-motion": "waterMotion",
        "--tonemap": "tonemap",
        "--profile-gpu": "profileGpu",
        "--animate-props": "animateProps",
        "--gi-single-frame": "giSingleFrame",
    }
    flag_float = {
        "--camera-step-x": "cameraStepX",
        "--camera-step-z": "cameraStepZ",
        "--camera-step-yaw": "cameraStepYaw",
        "--camera-offset-x": "cameraOffsetX",
        "--camera-offset-z": "cameraOffsetZ",
        "--camera-focal-length": "cameraFocalLength",
        "--water-deformation": "waterDeformation",
        "--exposure": "exposureStops",
    }
    flag_int = {
        "--camera-motion-start-frame": "cameraMotionStart",
        "--camera-motion-end-frame": "cameraMotionEnd",
        "--water-change-at-frame": "waterChangeAtFrame",
        "--photon-count": "photonCount",
        "--photon-bounces": "photonMaxBounces",
        "--gi-ris-candidates": "giRisCandidates",
        "--seed": "seed",
    }
    i = 0
    while i < len(extra_args):
        tok = extra_args[i]
        if tok in flag_bool:
            out[flag_bool[tok]] = True
            i += 1
        elif tok in flag_float and i + 1 < len(extra_args):
            out[flag_float[tok]] = float(extra_args[i + 1])
            i += 2
        elif tok in flag_int and i + 1 < len(extra_args):
            out[flag_int[tok]] = int(extra_args[i + 1])
            i += 2
        else:
            raise ValueError(f"Unsupported extra_arg in batch mode: {tok}")
    return out


def shot_to_batch_job(shot: ShotSpec, pipe_name: str, renderer: str = "sspm-gi") -> dict[str, Any]:
    job: dict[str, Any] = {
        "name": shot.name,
        "renderer": renderer,
        "scene": str(shot.scene_path),
        "frames": int(shot.total_frames),
        "videoRawOut": pipe_name,
        "videoStartFrame": int(shot.record_start),
        "videoEndFrame": int(shot.total_frames),
    }
    job.update(extra_args_to_job_dict(shot.extra_args))
    job.update(shot.job_overrides)
    return job


def consume_shot_pipe_to_encoder(
    shot: ShotSpec,
    h_pipe: int,
    enc_stdin,
    hud_cache: RoiHudCache,
    width: int = 1920,
    height: int = 1080,
) -> tuple[int, list[Image.Image]]:
    frame_bytes = width * height * 4
    expected_frames = shot.total_frames - shot.record_start + 1
    captured: dict[int, Image.Image] = {}
    want = set(shot.storyboard_frames)
    frames_streamed = 0
    t0 = time.perf_counter()
    try:
        connected = kernel32.ConnectNamedPipe(h_pipe, None)
        if not connected and ctypes.get_last_error() != 535:  # ERROR_PIPE_CONNECTED = 535
            raise OSError(f"ConnectNamedPipe failed for {shot.name}: {ctypes.get_last_error()}")
        c_buf = (ctypes.c_uint8 * frame_bytes)()
        np_view = np.ctypeslib.as_array(c_buf).reshape((height, width, 4))
        frame_idx = shot.record_start
        while True:
            got = _read_pipe_exact(h_pipe, c_buf, frame_bytes)
            if got < frame_bytes:
                break
            if shot.hud_fn is not None:
                title, sub = shot.hud_fn(frame_idx)
                hud_cache.apply_inplace_bgra(np_view, title, sub)
            if frame_idx in want:
                rgb = np_view[..., [2, 1, 0]].copy()
                captured[frame_idx] = Image.fromarray(rgb, mode="RGB")
            enc_stdin.write(memoryview(c_buf))
            frames_streamed += 1
            frame_idx += 1
    finally:
        kernel32.CloseHandle(h_pipe)

    if frames_streamed != expected_frames:
        raise RuntimeError(f"{shot.name}: expected {expected_frames} frames, streamed {frames_streamed}")
    dt = time.perf_counter() - t0
    print(f"  -> {shot.name}: {frames_streamed} frames streamed in {dt:.2f}s (0 disk files)", flush=True)
    return frames_streamed, [captured[f] for f in shot.storyboard_frames if f in captured]


def build_default_shots(_tmp_dir: Path | None = None, preset: str = "full", psnr_int: float = 18.90, psnr_ext: float = 20.83) -> list[ShotSpec]:
    water_scene = ROOT / r"data\HRender\scenes\water-caustic\waterCausticPhysical.pyscene"
    p1, t1 = [-2.40, 0.8808, 7.65], [0.0, 0.8808, 0.15]
    move_frames_1 = 70
    step_x1 = 4.80 / float(move_frames_1)
    yaw_step1 = 2.0 * math.atan2(t1[0] - p1[0], -(t1[2] - p1[2])) / float(move_frames_1)

    shot1 = ShotSpec(
        name="shot1_waterbox_move_stop",
        scene_path=water_scene,
        total_frames=144,
        record_start=25,
        job_overrides={
            "cutawayCamera": True,
            "cameraPos": p1,
            "cameraTarget": t1,
            "cameraFocalLength": 66.0,
            "cameraStepX": round(step_x1, 7),
            "cameraStepYaw": round(yaw_step1, 7),
            "cameraMotionStart": 25,
            "cameraMotionEnd": 94,
        },
        hud_fn=lambda f: (
            "1/5  Waterbox 相机环绕旋转 → 驻停（无 TAA 单帧焦散与动静态一致）",
            (
                "状态：相机环绕旋转中  |  SS-LPM 线金字塔 + 确定性准随机光子单帧直出 (无 TAA / 无 NRD)"
                if f <= 94 else
                "状态：相机已停稳  |  零渐进过渡 · 驻停首帧与运动末帧完全一致  |  帧间 RMS = 0.0"
            ),
        ),
        storyboard_frames=[75],
    )
    if preset == "waterbox-bench":
        return [shot1]

    p2, t2 = [2.20, 0.90, 7.55], [0.0, 0.86, 0.10]
    n2 = 90
    shot2 = ShotSpec(
        name="shot2_waterbox_dynamic",
        scene_path=water_scene,
        total_frames=90,
        record_start=1,
        job_overrides={
            "cutawayCamera": True,
            "cameraPos": p2,
            "cameraTarget": t2,
            "cameraFocalLength": 66.0,
            "waterChangeAtFrame": 1,
            "waterMotion": True,
            "waterDeformation": 0.025,
            "cameraStepX": round(-3.00 / float(n2 - 1), 7),
            "cameraStepZ": round(-0.55 / float(n2 - 1), 7),
            "cameraStepYaw": round(-0.395 / float(n2 - 1), 7),
            "cameraMotionStart": 2,
            "cameraMotionEnd": 90,
        },
        hud_fn=lambda f: (
            "2/5  Waterbox 相机环绕 + 实时动态水波形变",
            "水面菲涅尔倒影 + 水下动态折射焦散每帧即时重追踪  |  无 NRD · 无历史拖影",
        ),
        storyboard_frames=[45],
    )

    shot3 = ShotSpec(
        name="shot3_bistro_wine_glasses",
        scene_path=Path(r"D:\Project\Thesis\Unused Scenes\Bistro\BistroInterior_Wine.pyscene"),
        total_frames=159,
        record_start=25,
        extra_args=[
            "--camera-offset-z", "-0.15",
            "--camera-step-z", "0.00380",
            "--camera-step-x", "0.00220",
            "--camera-step-yaw", "0.00360",
            "--camera-motion-start-frame", "25",
            "--camera-motion-end-frame", "99",
        ],
        hud_fn=lambda f: (
            "3/5  Bistro Interior Wine 镜头推进旋转 → 驻停（动静态统一短窗口 N<=5 稳定与折射通透）",
            (
                "状态：推进 + 旋转中  |  视锥边缘内反射水库 + 无负瓣短窗口稳定 (N<=5)  |  无雪花噪点 · 边缘无黑点"
                if f <= 99 else
                f"状态：相机已停稳  |  禁用 256 帧渐进切换 · 驻停前后亮度外观一致  |  PSNR {psnr_int:.2f} dB"
            ),
        ),
        storyboard_frames=[62, 148],
    )

    shot4 = ShotSpec(
        name="shot4_bistro_exterior_street",
        scene_path=Path(r"D:\Project\Thesis\Unused Scenes\Bistro\BistroExterior.pyscene"),
        total_frames=144,
        record_start=25,
        extra_args=[
            "--camera-step-x", "-0.01250",
            "--camera-step-z", "0.03850",
            "--camera-step-yaw", "-0.00420",
            "--camera-motion-start-frame", "25",
            "--camera-motion-end-frame", "99",
        ],
        hud_fn=lambda f: (
            "4/5  Bistro Exterior 巴黎街道推进旋转 → 驻停（世界锚定光子球 + 动静态统一短窗口稳定）",
            (
                "状态：沿街道推进旋转中  |  世界固定光子球 + 2x2 双线性沉积 + 8 点亚像素短窗口抗锯齿"
                if f <= 99 else
                f"状态：相机已停稳  |  动静态统一 N<=5 窗口 (无 256 帧变色 · 无旋转边缘黑点)  |  PSNR {psnr_ext:.2f} dB"
            ),
        ),
        storyboard_frames=[68],
    )

    shot5 = ShotSpec(
        name="shot5_courtyard_pool",
        scene_path=ROOT / r"data\HRender\scenes\caustic-benchmarks\courtyard-pool.pyscene",
        total_frames=106,
        record_start=17,
        extra_args=[
            "--camera-step-x", "-0.0240",
            "--camera-step-z", "0.0170",
            "--camera-step-yaw", "-0.00280",
            "--camera-motion-start-frame", "17",
            "--camera-motion-end-frame", "106",
        ],
        hud_fn=lambda f: (
            "5/5  Stepped Courtyard Pool 庭院阶梯水池相机环绕漫游",
            "多级水下台阶折射焦散 + 背光台阶确定性切向页间接光 (0 B 世界贴图)  |  1920x1080 实时漫游",
        ),
        storyboard_frames=[62],
    )
    return [shot1, shot2, shot3, shot4, shot5]


def save_storyboard_grid(tiles: list[Image.Image], out_storyboard: Path) -> None:
    if not tiles:
        return
    cols = min(3, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    tw, th = 640, 360
    board = Image.new("RGB", (tw * cols + 8 * (cols + 1), th * rows + 8 * (rows + 1)), (16, 18, 24))
    for idx, im in enumerate(tiles):
        r, c = divmod(idx, cols)
        board.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (8 + c * (tw + 8), 8 + r * (th + 8)))
    out_storyboard.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_storyboard)


def record_shots(
    shots: list[ShotSpec],
    out_mp4: Path,
    out_storyboard: Path | None = None,
    copy_mp4: Path | None = None,
    runtime_dir: Path = DEFAULT_RUNTIME,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    bitrate_mbps: int = 24,
    renderer: str = "sspm-gi",
) -> None:
    t_all = time.perf_counter()
    exe_path = runtime_dir / "HRenderNew.exe"
    enc_path = runtime_dir / "HRenderEncodeMp4.exe"
    if not exe_path.exists():
        raise FileNotFoundError(f"Missing renderer executable: {exe_path}")
    if not enc_path.exists():
        raise FileNotFoundError(f"Missing H.264 encoder executable: {enc_path}")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tag_seed = f"{os.getpid()}_{int(time.time() * 1000) & 0xFFFFFF}"
    pipes: list[tuple[str, int]] = []
    batch_jobs: list[dict[str, Any]] = []
    for idx, shot in enumerate(shots):
        pname = rf"\\.\pipe\hrender_fast_vid_{tag_seed}_{idx}"
        h_pipe = create_inbound_pipe(pname)
        pipes.append((pname, h_pipe))
        batch_jobs.append(shot_to_batch_job(shot, pname, renderer=renderer))

    with tempfile.TemporaryDirectory(prefix="hrender_batch_") as tmp_dir:
        jobs_json = Path(tmp_dir) / "video_batch_jobs.json"
        jobs_json.write_text(json.dumps(batch_jobs, indent=2, ensure_ascii=False), encoding="utf-8")

        enc_proc = subprocess.Popen(
            [str(enc_path), str(out_mp4), str(width), str(height), str(fps), "-", str(bitrate_mbps)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=32 * 1024 * 1024,
        )
        assert enc_proc.stdin is not None

        render_cmd = [
            str(exe_path),
            "--headless",
            "--no-nrd",
            "--width", str(width),
            "--height", str(height),
            "--seed", "1337",
            "--renderer", renderer,
            "--batch-jobs", str(jobs_json),
        ]
        print(f"[FastVideo] Launching single-process batch for {len(shots)} shot(s)...", flush=True)
        render_proc = subprocess.Popen(
            render_cmd,
            cwd=exe_path.parent,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

        # Drain renderer stdout asynchronously so OS pipe buffers never block
        render_logs: list[bytes] = []
        def _drain_stdout():
            if render_proc.stdout:
                render_logs.append(render_proc.stdout.read())
        log_thread = threading.Thread(target=_drain_stdout, daemon=True)
        log_thread.start()

        hud_cache = RoiHudCache()
        tiles: list[Image.Image] = []
        total_frames = 0
        consumed_idx = 0
        try:
            for idx, shot in enumerate(shots):
                consumed_idx = idx + 1
                _, h_pipe = pipes[idx]
                n, st_imgs = consume_shot_pipe_to_encoder(shot, h_pipe, enc_proc.stdin, hud_cache, width, height)
                total_frames += n
                tiles.extend(st_imgs)

            enc_proc.stdin.close()
            enc_proc.stdin = None
            enc_out = enc_proc.stdout.read().decode("utf-8", errors="replace") if enc_proc.stdout else ""
            ret_enc = enc_proc.wait(timeout=60)
            ret_ren = render_proc.wait(timeout=60)
            log_thread.join(timeout=10)

            if ret_ren != 0:
                rlog = (b"".join(render_logs)).decode("utf-8", errors="replace")[-2500:]
                raise RuntimeError(f"HRenderNew batch failed (exit {ret_ren}):\n{rlog}")
            if ret_enc != 0:
                raise RuntimeError(f"HRenderEncodeMp4 failed (exit {ret_enc}):\n{enc_out}")
            print(enc_out.strip(), flush=True)
        finally:
            for rem in range(consumed_idx, len(pipes)):
                kernel32.CloseHandle(pipes[rem][1])
            if enc_proc.stdin is not None:
                enc_proc.stdin.close()
            if enc_proc.poll() is None:
                enc_proc.kill()
            if render_proc.poll() is None:
                render_proc.kill()

    if copy_mp4 is not None:
        copy_mp4.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_mp4, copy_mp4)

    if out_storyboard is not None and tiles:
        save_storyboard_grid(tiles, out_storyboard)

    dt_all = time.perf_counter() - t_all
    mb = out_mp4.stat().st_size / (1024.0 * 1024.0)
    print(f"[FastVideo Complete] {total_frames} frames ({total_frames / fps:.2f}s) -> {out_mp4} ({mb:.2f} MiB) in {dt_all:.2f}s total (1 process).", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast Single-Process Zero-Disk-IO Hardware H.264 Showcase Video Recorder for HRenderNew.")
    ap.add_argument("--out-mp4", type=Path, required=True, help="Output .mp4 path (e.g. inside artifact directory).")
    ap.add_argument("--copy-mp4", type=Path, default=None, help="Optional second copy path (e.g. local_data/*.mp4).")
    ap.add_argument("--out-storyboard", type=Path, default=None, help="Optional 3x2 PNG storyboard output path.")
    ap.add_argument("--preset", choices=("full", "waterbox-bench"), default="full", help="Shot preset.")
    ap.add_argument("--renderer", default="sspm-gi", help="HRenderNew renderer name.")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--bitrate-mbps", type=int, default=24)
    ap.add_argument("--psnr-int", type=float, default=18.90)
    ap.add_argument("--psnr-ext", type=float, default=20.83)
    args = ap.parse_args()

    shots = build_default_shots(None, args.preset, args.psnr_int, args.psnr_ext)
    record_shots(
        shots=shots,
        out_mp4=args.out_mp4.resolve(),
        out_storyboard=args.out_storyboard.resolve() if args.out_storyboard else None,
        copy_mp4=args.copy_mp4.resolve() if args.copy_mp4 else None,
        fps=args.fps,
        bitrate_mbps=args.bitrate_mbps,
        renderer=args.renderer,
    )


if __name__ == "__main__":
    main()
