from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import DecodeConfig, QCThresholds, Stage1Config
from .ingest import ClipSpec
from .pipeline import build_default_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EgoScale stage1 motion recovery pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    single_parser = subparsers.add_parser("single", help="Run one video")
    _add_common_args(single_parser)
    single_parser.add_argument("video_path", type=Path)
    single_parser.add_argument("--clip-id")
    single_parser.add_argument("--dataset-name")
    single_parser.add_argument("--task-label")
    single_parser.add_argument("--language-label")
    single_parser.add_argument("--capture-batch")

    batch_parser = subparsers.add_parser("batch", help="Run a manifest")
    _add_common_args(batch_parser)
    batch_parser.add_argument("manifest", type=Path)
    batch_parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop immediately when one clip fails",
    )

    plot_parser = subparsers.add_parser("plot-camera", help="Plot camera trajectory from camera_poses.jsonl")
    plot_parser.add_argument("camera_poses", type=Path)
    plot_parser.add_argument("--output", type=Path)
    plot_parser.add_argument("--title")
    return parser


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--artifacts-root", type=Path, default=Path("artifacts/stage1"))
    parser.add_argument("--processing-version", default="stage1.v0")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--min-duration-sec", type=float, default=1.0)
    parser.add_argument("--min-width", type=int, default=64)
    parser.add_argument("--min-height", type=int, default=64)
    parser.add_argument("--no-write-frames", action="store_true")
    parser.add_argument("--camera-tracked-ratio-min", type=float, default=0.85)
    parser.add_argument("--primary-hand-confidence-min", type=float, default=0.70)
    parser.add_argument("--max-consecutive-missing-frames", type=int, default=15)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "plot-camera":
        from .plot_camera_trajectory import build_default_plot_path, plot_camera_trajectory

        output_path = args.output or build_default_plot_path(args.camera_poses)
        written_path = plot_camera_trajectory(
            args.camera_poses,
            output_path,
            title=args.title,
        )
        print(json.dumps({"camera_poses": str(args.camera_poses), "output": str(written_path)}, ensure_ascii=False))
        return 0

    config = Stage1Config(
        artifacts_root=args.artifacts_root,
        processing_version=args.processing_version,
        overwrite=args.overwrite,
        min_duration_sec=args.min_duration_sec,
        min_width=args.min_width,
        min_height=args.min_height,
        decode=DecodeConfig(write_frames=not args.no_write_frames),
        qc=QCThresholds(
            min_camera_tracked_ratio=args.camera_tracked_ratio_min,
            min_primary_hand_confidence=args.primary_hand_confidence_min,
            max_consecutive_missing_frames=args.max_consecutive_missing_frames,
        ),
    )
    pipeline = build_default_pipeline(config)

    if args.command == "single":
        result = pipeline.run(
            ClipSpec(
                video_path=args.video_path,
                clip_id=args.clip_id,
                dataset_name=args.dataset_name,
                task_label=args.task_label,
                language_label=args.language_label,
                capture_batch=args.capture_batch,
            )
        )
        print(json.dumps(result.to_dict(), ensure_ascii=False))
        return 1 if result.error else 0

    manifest_specs = _load_manifest(args.manifest)
    results = pipeline.run_batch(manifest_specs, continue_on_error=not args.stop_on_error)
    for result in results:
        print(json.dumps(result.to_dict(), ensure_ascii=False))
    return 1 if any(result.error for result in results) else 0


def _load_manifest(path: Path) -> list[ClipSpec]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        payloads = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        raw_payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw_payload, list):
            payloads = raw_payload
        elif isinstance(raw_payload, dict) and isinstance(raw_payload.get("clips"), list):
            payloads = raw_payload["clips"]
        else:
            raise ValueError(f"Unsupported manifest structure: {path}")
    return [ClipSpec.from_dict(payload) for payload in payloads]


if __name__ == "__main__":
    sys.exit(main())
