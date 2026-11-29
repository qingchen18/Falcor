"""Compare the archived Lens frame with double refraction through an ideal sphere."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.font_manager import FontProperties
import numpy as np


HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent
# Geometry of lens_focus() in data/HRender/scenes/caustic-benchmarks/caustic_scenes.py.
LAMP = np.array([-1.02, 2.82, 0.65])
CENTER = np.array([0.0, 0.89, 0.0])
RADIUS = 0.53
IOR = 1.52


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def dot(a, b):
    return np.sum(a * b, axis=-1, keepdims=True)


def refract(direction, normal, eta):
    cosine = -dot(direction, normal)
    discriminant = 1.0 - eta**2 * (1.0 - cosine**2)
    return eta * direction + (eta * cosine - np.sqrt(discriminant)) * normal


def floor_hit(theta, radial, axis):
    theta = np.asarray(theta)[..., None]
    direction = np.cos(theta) * axis + np.sin(theta) * radial
    offset = LAMP - CENTER
    b = dot(direction, offset)
    entry = LAMP + (-b - np.sqrt(b**2 - dot(offset, offset) + RADIUS**2)) * direction
    through = refract(direction, unit(entry - CENTER), 1.0 / IOR)
    exit_point = entry - 2.0 * dot(entry - CENTER, through) / dot(through, through) * through
    outgoing = refract(through, unit(CENTER - exit_point), IOR)
    distance = -exit_point[..., 1:2] / outgoing[..., 1:2]
    return np.where(distance > 0, exit_point + distance * outgoing, np.nan)


def sphere_caustic():
    axis = unit(CENTER - LAMP)
    horizontal = unit(np.cross([0.0, 1.0, 0.0], axis))
    vertical = np.cross(axis, horizontal)
    azimuth = np.linspace(0, 2 * np.pi, 181)
    radial = np.cos(azimuth[:, None]) * horizontal + np.sin(azimuth[:, None]) * vertical
    limit = np.arcsin(RADIUS / np.linalg.norm(CENTER - LAMP))
    theta = np.linspace(limit / 1000, limit * 0.998, 512)

    # At fixed azimuth all floor hits lie on one line. Its first turning point
    # is the fold. Find that zero from geometry alone, before loading any image.
    def slope(angle, basis):
        step = 1e-6
        delta = floor_hit(angle + step, basis, axis) - floor_hit(angle - step, basis, axis)
        return np.sum(delta * basis, axis=-1) / (2 * step)

    def first_zero(function):
        values = function(theta[None, :], radial[:, None, :])
        brackets = values[:, :-1] * values[:, 1:] < 0
        if not brackets.any(axis=1).all():
            raise ValueError("The spherical ray family does not cross zero as expected.")
        first = np.argmax(brackets, axis=1)
        lo, hi = theta[first], theta[first + 1]
        sign_lo = np.sign(values[np.arange(len(radial)), first])
        for _ in range(34):
            mid = (lo + hi) * 0.5
            same = np.sign(function(mid, radial)) == sign_lo
            lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
        return (lo + hi) * 0.5

    axial_hit = CENTER - CENTER[1] / axis[1] * axis

    def distance_from_axis(angle, basis):
        return np.sum((floor_hit(angle, basis, axis) - axial_hit) * basis, axis=-1)

    # A ring of off-axis emission directions must also land at the axial hit.
    # This distinguishes a focus from the point hit by the central ray alone.
    cone = first_zero(distance_from_axis)
    if not np.allclose(floor_hit(cone, radial, axis), axial_hit, rtol=0, atol=1e-8):
        raise ValueError("The off-axis rays do not converge at the predicted position.")
    return axial_hit, floor_hit(first_zero(slope), radial, axis), np.rad2deg(cone)


def project(points, matrix):
    homogeneous = np.c_[points, np.ones(len(points))]
    clip = homogeneous @ matrix.T
    return (clip[:, :2] / clip[:, 3:4] * [1, -1] + 1) * [960, 540]


def main():
    axial_hit, fold, cone = sphere_caustic()
    record = json.loads((OUTPUT / "SSPM-Surface-Replay-20261112/lens.json").read_text(encoding="utf-8"))
    camera = np.asarray(record["camera"]["viewProjectionIndexedRows"])
    center = project(axial_hit[None, :], camera)[0]
    ring = project(fold, camera)
    left, top = record["reference"]["roi"][:2]
    with np.load(OUTPUT / "SSPM-Receiver-Study-20261112/lens/lens-linear-fields.npz") as fields:
        weights = np.array([0.2126, 0.7152, 0.0722])
        reference = fields["reference"] @ weights
        estimate = (fields["unchangedRadiance"] + fields["radianceWeight"] * fields["o256Flux"][..., None]) @ weights
    peak_y, peak_x = np.unravel_index(reference.argmax(), reference.shape)
    ref_peak = reference[peak_y, peak_x]
    x, y = np.floor(center).astype(int)
    x0, x1, y0, y1 = x - 18, x + 19, y - 11, y + 12
    rows = slice(y0 - top, y1 - top)
    cols = slice(x0 - left, x1 - left)
    zh = FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name()
    plt.rcParams.update({"font.family": [zh, "DejaVu Sans"], "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    fig.subplots_adjust(left=.034, right=.987, bottom=.24, top=.77, wspace=.28)
    fig.text(.035, .92, "同一机位下的玻璃球焦点", size=18, weight="bold")
    cmap = plt.get_cmap("magma")
    for ax, array, title in zip(axes[:2], (estimate, reference), ("O256 单帧", "独立光追参考 · 32,768 spp")):
        ax.imshow(array[rows, cols] / ref_peak, cmap=cmap, norm=LogNorm(.001, 1),
                  interpolation="nearest", extent=(x0, x1, y1, y0), origin="upper")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_axis_off()
    axes[1].plot(ring[:, 0], ring[:, 1], lw=1.2, ls="--", color="#5eedd8")
    axes[1].plot(*center, marker="+", ms=9, markeredgewidth=1.5, color="#5eedd8")
    ax = axes[2]
    pixels = np.arange(x0, x1) + .5
    ax.plot(pixels, reference[y - top, cols] / ref_peak, color="#245a63", lw=1.7, label="参考")
    ax.plot(pixels, estimate[y - top, cols] / ref_peak, color="#bd5338", lw=1.7, label="O256")
    ax.set(xlim=(x0, x1), ylim=(0, 1.04), xlabel="原图横坐标", yticks=[0, .5, 1])
    ax.set_title(f"穿过焦点的亮度剖面 · 第 {y} 行", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=.2)
    fig.text(.035, .065, "左、中共用对数亮度色标。青色十字和虚线由理想球面两次折射预测。右图使用线性亮度，以参考峰值为 1。", fontsize=10)
    fig.savefig(HERE / "lens-focus.png", dpi=150, facecolor="white")
    plt.close(fig)
    print(json.dumps({"axisPixel": center.tolist(), "referencePeakPixel": [int(peak_x + left), int(peak_y + top)],
                      "axialConeAngleDegrees": [float(cone.min()), float(cone.max())],
                      "foldPixelBounds": [ring.min(axis=0).tolist(), ring.max(axis=0).tolist()],
                      "cropMeanLuminanceRatio": float(estimate.mean() / reference.mean()),
                      "cropPeakLuminanceRatio": float(estimate.max() / ref_peak)}))


if __name__ == "__main__":
    main()
