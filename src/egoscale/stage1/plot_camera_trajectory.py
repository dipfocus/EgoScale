from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .utils import atomic_write_text

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "egoscale-mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "egoscale-cache"))

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - validated at runtime in the plotter.
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]


_STATE_TO_LEVEL = {
    "lost": 0,
    "tracked": 1,
    "relocalized": 2,
}

_STATE_TO_COLOR = {
    "lost": "#c0392b",
    "tracked": "#1f8f4c",
    "relocalized": "#d68910",
}


@dataclass(slots=True, frozen=True)
class CameraTrajectoryPoint:
    frame_id: int
    timestamp_sec: float
    tracking_state: str
    translation: tuple[float, float, float] | None


def load_camera_trajectory(camera_poses_path: Path) -> list[CameraTrajectoryPoint]:
    rows = [
        json.loads(line)
        for line in camera_poses_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [
        CameraTrajectoryPoint(
            frame_id=int(row["frame_id"]),
            timestamp_sec=float(row["timestamp_sec"]),
            tracking_state=str(row["tracking_state"]),
            translation=tuple(row["T_world_camera"]["translation"])  # type: ignore[arg-type]
            if row.get("T_world_camera") is not None
            else None,
        )
        for row in rows
    ]


def plot_camera_trajectory(
    camera_poses_path: Path,
    output_path: Path,
    *,
    title: str | None = None,
) -> Path:
    _ensure_matplotlib()
    points = load_camera_trajectory(camera_poses_path)
    if not points:
        raise ValueError(f"No camera poses found in {camera_poses_path}")

    tracked_points = [point for point in points if point.translation is not None]
    tracked_ratio = len(tracked_points) / len(points)
    lost_count = sum(point.tracking_state == "lost" for point in points)
    relocalized_count = sum(point.tracking_state == "relocalized" for point in points)

    figure, axes = plt.subplots(
        3,
        1,
        figsize=(11, 10),
        gridspec_kw={"height_ratios": [2.3, 1.2, 1.0]},
        constrained_layout=True,
    )

    _plot_topdown_trajectory(axes[0], tracked_points, title or camera_poses_path.parent.name)
    _plot_xyz_over_time(axes[1], tracked_points)
    _plot_tracking_timeline(axes[2], points)

    figure.suptitle(
        (
            f"{title or camera_poses_path.parent.name} | "
            f"tracked_ratio={tracked_ratio:.3f} | "
            f"lost={lost_count} | relocalized={relocalized_count}"
        ),
        fontsize=12,
        fontweight="bold",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)

    summary_path = output_path.with_suffix(".txt")
    atomic_write_text(
        summary_path,
        "\n".join(
            (
                f"camera_poses={camera_poses_path}",
                f"frames={len(points)}",
                f"tracked_frames={len(tracked_points)}",
                f"tracked_ratio={tracked_ratio:.6f}",
                f"lost_frames={lost_count}",
                f"relocalized_frames={relocalized_count}",
            )
        )
        + "\n",
    )
    return output_path


def _plot_topdown_trajectory(axis, tracked_points: list[CameraTrajectoryPoint], title: str) -> None:
    if not tracked_points:
        axis.set_title("Trajectory")
        axis.text(0.5, 0.5, "No tracked poses", ha="center", va="center", transform=axis.transAxes)
        axis.axis("off")
        return

    x_values = [point.translation[0] for point in tracked_points if point.translation is not None]
    z_values = [point.translation[2] for point in tracked_points if point.translation is not None]
    state_colors = [_STATE_TO_COLOR.get(point.tracking_state, "#4c4c4c") for point in tracked_points]
    axis.plot(x_values, z_values, color="#8fa4b8", linewidth=1.4, alpha=0.8)
    axis.scatter(x_values, z_values, c=state_colors, s=14, linewidths=0)
    axis.scatter([x_values[0]], [z_values[0]], c="#2e86de", s=50, label="start")
    axis.scatter([x_values[-1]], [z_values[-1]], c="#2d3436", s=50, label="end")
    axis.set_title("Top-Down Trajectory (X-Z)")
    axis.set_xlabel("x")
    axis.set_ylabel("z")
    axis.grid(True, alpha=0.25)
    axis.axis("equal")
    axis.legend(loc="best")


def _plot_xyz_over_time(axis, tracked_points: list[CameraTrajectoryPoint]) -> None:
    axis.set_title("Translation Over Time")
    if not tracked_points:
        axis.text(0.5, 0.5, "No tracked poses", ha="center", va="center", transform=axis.transAxes)
        axis.axis("off")
        return

    timestamps = [point.timestamp_sec for point in tracked_points]
    x_values = [point.translation[0] for point in tracked_points if point.translation is not None]
    y_values = [point.translation[1] for point in tracked_points if point.translation is not None]
    z_values = [point.translation[2] for point in tracked_points if point.translation is not None]
    axis.plot(timestamps, x_values, label="x", color="#2e86de", linewidth=1.2)
    axis.plot(timestamps, y_values, label="y", color="#8e44ad", linewidth=1.2)
    axis.plot(timestamps, z_values, label="z", color="#16a085", linewidth=1.2)
    axis.set_xlabel("time (sec)")
    axis.set_ylabel("translation")
    axis.grid(True, alpha=0.25)
    axis.legend(loc="best")


def _plot_tracking_timeline(axis, points: list[CameraTrajectoryPoint]) -> None:
    timestamps = [point.timestamp_sec for point in points]
    levels = [_STATE_TO_LEVEL.get(point.tracking_state, -1) for point in points]
    colors = [_STATE_TO_COLOR.get(point.tracking_state, "#4c4c4c") for point in points]
    axis.scatter(timestamps, levels, c=colors, s=24)
    axis.set_title("Tracking State Timeline")
    axis.set_xlabel("time (sec)")
    axis.set_yticks([0, 1, 2], labels=["lost", "tracked", "relocalized"])
    axis.set_ylim(-0.5, 2.5)
    axis.grid(True, alpha=0.25)


def _ensure_matplotlib() -> None:
    if plt is None:
        raise RuntimeError("plot_camera_trajectory requires matplotlib to be installed")


def build_default_plot_path(camera_poses_path: Path) -> Path:
    artifact_dir = camera_poses_path.parent
    return artifact_dir / "plots" / "camera_trajectory.png"
