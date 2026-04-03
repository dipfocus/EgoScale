from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np

from egoscale.stage1.config import QCThresholds, Stage1Config
from egoscale.stage1.normalize import NormalizedOutputs
from egoscale.stage1.pipeline import build_default_pipeline
from egoscale.stage1.plot_camera_trajectory import build_default_plot_path, plot_camera_trajectory
from egoscale.stage1.qc import QualityEvaluator
from egoscale.stage1.schemas import (
    CameraPoseFrame,
    HandPoseFrame,
    QCDecision,
    TrackingState,
)


class RealVideoPipelineTests(unittest.TestCase):
    def test_pipeline_exports_expected_artifacts_from_real_video(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_path, intrinsics = self._create_real_video(root / "demo.mp4")
            pipeline = build_default_pipeline(
                Stage1Config(
                    artifacts_root=root / "artifacts",
                    qc=QCThresholds(
                        min_camera_tracked_ratio=0.65,
                        min_primary_hand_confidence=0.55,
                        max_consecutive_missing_frames=6,
                    ),
                )
            )

            result = pipeline.run(
                self._clip_spec(video_path, intrinsics)
            )

            self.assertIsNone(result.error)

            artifact_dir = Path(result.artifact_dir)
            self.assertTrue((artifact_dir / "metadata.json").exists())
            self.assertTrue((artifact_dir / "camera_poses.jsonl").exists())
            self.assertTrue((artifact_dir / "hand_poses.jsonl").exists())
            self.assertTrue((artifact_dir / "qc.json").exists())
            self.assertTrue((artifact_dir / "logs" / "slam.log").exists())
            self.assertTrue((artifact_dir / "logs" / "hand_pose.log").exists())

            metadata = json.loads((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["num_frames"], 36)

            camera_rows = [
                json.loads(line)
                for line in (artifact_dir / "camera_poses.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            hand_rows = [
                json.loads(line)
                for line in (artifact_dir / "hand_poses.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(camera_rows), 36)
            self.assertEqual(len(hand_rows), 36)
            self.assertGreater(
                sum(row["tracking_state"] != "lost" for row in camera_rows),
                2,
            )
            self.assertGreater(
                sum(bool(row["hands"]) for row in hand_rows),
                20,
            )
            self.assertTrue(
                all(len(row["hands"][0]["keypoints_3d"]) == 21 for row in hand_rows if row["hands"])
            )
            slam_log = (artifact_dir / "logs" / "slam.log").read_text(encoding="utf-8")
            hand_log = (artifact_dir / "logs" / "hand_pose.log").read_text(encoding="utf-8")
            self.assertIn("camera_backend=opencv", slam_log)
            self.assertIn("hand_backend=opencv", hand_log)

    def test_pipeline_skips_reusable_result_for_real_video(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_path, intrinsics = self._create_real_video(root / "demo.mp4")
            pipeline = build_default_pipeline(
                Stage1Config(
                    artifacts_root=root / "artifacts",
                    qc=QCThresholds(
                        min_camera_tracked_ratio=0.65,
                        min_primary_hand_confidence=0.55,
                        max_consecutive_missing_frames=6,
                    ),
                )
            )
            spec = self._clip_spec(video_path, intrinsics)

            first = pipeline.run(spec)
            second = pipeline.run(spec)

            self.assertFalse(first.skipped)
            self.assertTrue(second.skipped)
            self.assertEqual(first.decision, second.decision)

    def test_plot_camera_generates_png_from_real_video_result(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_path, intrinsics = self._create_real_video(root / "demo.mp4")
            pipeline = build_default_pipeline(Stage1Config(artifacts_root=root / "artifacts"))
            result = pipeline.run(self._clip_spec(video_path, intrinsics))

            camera_poses_path = Path(result.artifact_dir) / "camera_poses.jsonl"
            output_path = build_default_plot_path(camera_poses_path)
            written_path = plot_camera_trajectory(camera_poses_path, output_path, title="demo")

            self.assertEqual(written_path, output_path)
            self.assertTrue(output_path.exists())
            self.assertTrue(output_path.with_suffix(".txt").exists())
            self.assertGreater(output_path.stat().st_size, 0)

    def test_camera_tracker_relocalizes_after_real_video_occlusion(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_path, intrinsics = self._create_real_video(
                root / "occluded.mp4",
                blank_frame_ids={14, 15, 16},
            )
            pipeline = build_default_pipeline(
                Stage1Config(
                    artifacts_root=root / "artifacts",
                    qc=QCThresholds(
                        min_camera_tracked_ratio=0.4,
                        min_primary_hand_confidence=0.5,
                        max_consecutive_missing_frames=10,
                    ),
                )
            )

            result = pipeline.run(self._clip_spec(video_path, intrinsics))

            self.assertIsNone(result.error)
            camera_rows = [
                json.loads(line)
                for line in (Path(result.artifact_dir) / "camera_poses.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            states = [row["tracking_state"] for row in camera_rows]
            self.assertIn("lost", states)
            self.assertIn("relocalized", states)

    @staticmethod
    def _clip_spec(video_path: Path, intrinsics: dict[str, float]):
        from egoscale.stage1.ingest import ClipSpec

        return ClipSpec(
            video_path=video_path,
            extra={"camera_intrinsics": intrinsics},
        )

    def _create_real_video(
        self,
        video_path: Path,
        *,
        blank_frame_ids: set[int] | None = None,
    ) -> tuple[Path, dict[str, float]]:
        blank_frame_ids = blank_frame_ids or set()
        width = 640
        height = 360
        fps = 30.0
        frame_count = 36
        intrinsics = {
            "fx": 520.0,
            "fy": 520.0,
            "cx": width / 2.0,
            "cy": height / 2.0,
        }
        rng = np.random.default_rng(17)
        world_points = rng.uniform(
            low=np.array([-2.0, -1.4, 4.5]),
            high=np.array([2.0, 1.4, 8.5]),
            size=(300, 3),
        ).astype(np.float64)
        feature_orientations = rng.uniform(0.0, np.pi, size=len(world_points))
        feature_lengths = rng.integers(4, 10, size=len(world_points))
        feature_tones = rng.integers(120, 245, size=len(world_points))
        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Failed to create video: {video_path}")

        for frame_id in range(frame_count):
            frame = np.full((height, width, 3), (24, 24, 28), dtype=np.uint8)
            if frame_id not in blank_frame_ids:
                self._draw_background(
                    frame=frame,
                    world_points=world_points,
                    intrinsics=intrinsics,
                    feature_orientations=feature_orientations,
                    feature_lengths=feature_lengths,
                    feature_tones=feature_tones,
                    frame_id=frame_id,
                )
                self._draw_hand(frame=frame, frame_id=frame_id)
            writer.write(frame)
        writer.release()
        return video_path, intrinsics

    @staticmethod
    def _draw_background(
        *,
        frame: np.ndarray,
        world_points: np.ndarray,
        intrinsics: dict[str, float],
        feature_orientations: np.ndarray,
        feature_lengths: np.ndarray,
        feature_tones: np.ndarray,
        frame_id: int,
    ) -> None:
        camera_position = np.array([frame_id * 0.008, 0.0, 0.0], dtype=np.float64)
        camera_points = world_points - camera_position
        valid = camera_points[:, 2] > 0.1
        camera_points = camera_points[valid]
        feature_orientations = feature_orientations[valid]
        feature_lengths = feature_lengths[valid]
        feature_tones = feature_tones[valid]
        u = intrinsics["fx"] * (camera_points[:, 0] / camera_points[:, 2]) + intrinsics["cx"]
        v = intrinsics["fy"] * (camera_points[:, 1] / camera_points[:, 2]) + intrinsics["cy"]
        for (x, y), orientation, length, tone in zip(
            np.stack([u, v], axis=1),
            feature_orientations,
            feature_lengths,
            feature_tones,
        ):
            x_i = int(round(x))
            y_i = int(round(y))
            if 8 <= x_i < frame.shape[1] - 8 and 8 <= y_i < frame.shape[0] - 8:
                color = (int(tone), int(tone), int(tone))
                dx = int(round(np.cos(orientation) * length))
                dy = int(round(np.sin(orientation) * length))
                cv2.line(frame, (x_i - dx, y_i - dy), (x_i + dx, y_i + dy), color, thickness=1)
                cv2.circle(frame, (x_i, y_i), max(1, length // 3), color, thickness=-1)

    @staticmethod
    def _draw_hand(*, frame: np.ndarray, frame_id: int) -> None:
        color = (90, 140, 190)
        hand_x = 450 + int(18 * np.sin(frame_id * 0.25))
        hand_y = 235 + int(6 * np.cos(frame_id * 0.17))
        palm_center = (hand_x, hand_y)

        cv2.ellipse(frame, palm_center, (42, 52), 0, 0, 360, color, thickness=-1)
        cv2.rectangle(frame, (hand_x - 18, hand_y + 35), (hand_x + 18, hand_y + 82), color, thickness=-1)

        finger_offsets = (-34, -16, 0, 16, 34)
        finger_lengths = (38, 54, 62, 56, 42)
        finger_widths = (14, 14, 15, 14, 13)
        for offset, length, width in zip(finger_offsets, finger_lengths, finger_widths):
            x0 = hand_x + offset - width // 2
            x1 = hand_x + offset + width // 2
            y0 = hand_y - length
            y1 = hand_y + 6
            cv2.rectangle(frame, (x0, y0), (x1, y1), color, thickness=-1)
            cv2.circle(frame, (hand_x + offset, y0), width // 2, color, thickness=-1)

        thumb_points = np.array(
            [
                [hand_x - 50, hand_y + 4],
                [hand_x - 76, hand_y + 28],
                [hand_x - 60, hand_y + 48],
                [hand_x - 24, hand_y + 26],
            ],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(frame, thumb_points, color)


class NormalizeAndQCTests(unittest.TestCase):
    def test_qc_rejects_missing_camera_and_hands(self) -> None:
        outputs = NormalizedOutputs(
            camera_frames=(
                CameraPoseFrame(0, 0.0, TrackingState.LOST, None),
                CameraPoseFrame(1, 1 / 30.0, TrackingState.LOST, None),
            ),
            hand_frames=(
                HandPoseFrame(0, 0.0, ()),
                HandPoseFrame(1, 1 / 30.0, ()),
            ),
        )
        qc_report = QualityEvaluator().evaluate(
            outputs,
            QCThresholds(
                min_camera_tracked_ratio=0.85,
                min_primary_hand_confidence=0.7,
                max_consecutive_missing_frames=1,
            ),
        )

        self.assertEqual(qc_report.decision, QCDecision.REJECT)
        self.assertTrue(any("camera" in reason for reason in qc_report.reasons))
        self.assertTrue(any("hand" in reason for reason in qc_report.reasons))


if __name__ == "__main__":
    unittest.main()
