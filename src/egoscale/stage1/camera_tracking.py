from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .decode import DecodedClip
from .ingest import IngestedClip
from .schemas import CameraPoseFrame, Pose, TrackingState

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - validated at runtime in the tracker.
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]


@dataclass(slots=True)
class CameraTrackingResult:
    frames: tuple[CameraPoseFrame, ...]
    metrics: dict[str, Any] = field(default_factory=dict)
    logs: tuple[str, ...] = ()


class CameraTracker(Protocol):
    def track(self, decoded_clip: DecodedClip, clip: IngestedClip) -> CameraTrackingResult:
        ...


@dataclass(slots=True, frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float

    def matrix(self):
        if np is None:  # pragma: no cover - import guard.
            raise RuntimeError("numpy is required to build the camera intrinsics matrix")
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )


@dataclass(slots=True)
class _FrameObservation:
    frame_id: int
    timestamp_sec: float
    image_path: Path
    keypoints: list[Any]
    descriptors: Any
    rotation_world_camera: Any
    translation_world_camera: Any


class OpenCVCameraTracker:
    def __init__(
        self,
        *,
        max_features: int = 2000,
        match_ratio_test: float = 0.75,
        min_matches: int = 40,
        min_inliers: int = 24,
        ransac_probability: float = 0.999,
        ransac_threshold_px: float = 1.0,
        assumed_focal_scale: float = 1.2,
    ) -> None:
        self.max_features = max_features
        self.match_ratio_test = match_ratio_test
        self.min_matches = min_matches
        self.min_inliers = min_inliers
        self.ransac_probability = ransac_probability
        self.ransac_threshold_px = ransac_threshold_px
        self.assumed_focal_scale = assumed_focal_scale

    def track(self, decoded_clip: DecodedClip, clip: IngestedClip) -> CameraTrackingResult:
        self._ensure_runtime_dependencies()
        frames = decoded_clip.frames
        if not frames:
            return CameraTrackingResult(
                frames=(),
                metrics={
                    "tracked_ratio": 0.0,
                    "tracked_frame_count": 0,
                    "lost_frame_count": 0,
                    "relocalized_frame_count": 0,
                },
                logs=("camera_backend=opencv", "frames=0"),
            )

        intrinsics, intrinsics_source = self._resolve_intrinsics(clip, frames[0])
        orb = cv2.ORB_create(nfeatures=self.max_features)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        reference_observation = self._load_observation(
            frame_id=frames[0].frame_id,
            timestamp_sec=frames[0].timestamp_sec,
            image_path=frames[0].image_path,
            orb=orb,
        )
        identity_rotation = np.eye(3, dtype=np.float64)
        zero_translation = np.zeros((3, 1), dtype=np.float64)
        reference_observation.rotation_world_camera = identity_rotation
        reference_observation.translation_world_camera = zero_translation

        outputs = [
            CameraPoseFrame(
                frame_id=frames[0].frame_id,
                timestamp_sec=frames[0].timestamp_sec,
                tracking_state=TrackingState.TRACKED,
                T_world_camera=self._pose_from_rt(identity_rotation, zero_translation),
            )
        ]
        tracked_frame_count = 1
        lost_frame_count = 0
        relocalized_frame_count = 0
        consecutive_lost = 0
        successful_match_counts: list[int] = []
        successful_inlier_counts: list[int] = []
        success_translations: list[float] = []
        reference_gaps: list[int] = []

        for frame in frames[1:]:
            current_observation = self._load_observation(
                frame_id=frame.frame_id,
                timestamp_sec=frame.timestamp_sec,
                image_path=frame.image_path,
                orb=orb,
            )
            frame_result = self._estimate_frame_pose(
                intrinsics=intrinsics,
                matcher=matcher,
                reference_observation=reference_observation,
                current_observation=current_observation,
                fps=clip.metadata.fps,
            )

            if frame_result is None:
                outputs.append(
                    CameraPoseFrame(
                        frame_id=frame.frame_id,
                        timestamp_sec=frame.timestamp_sec,
                        tracking_state=TrackingState.LOST,
                        T_world_camera=None,
                    )
                )
                lost_frame_count += 1
                consecutive_lost += 1
                continue

            (
                current_rotation,
                current_translation,
                inlier_count,
                match_count,
                translation_magnitude,
                reference_gap,
            ) = frame_result
            tracking_state = (
                TrackingState.RELOCALIZED
                if consecutive_lost > 0 or reference_gap > 1
                else TrackingState.TRACKED
            )
            if tracking_state is TrackingState.RELOCALIZED:
                relocalized_frame_count += 1
            consecutive_lost = 0
            tracked_frame_count += 1
            successful_match_counts.append(match_count)
            successful_inlier_counts.append(inlier_count)
            success_translations.append(translation_magnitude)
            reference_gaps.append(reference_gap)

            current_observation.rotation_world_camera = current_rotation
            current_observation.translation_world_camera = current_translation
            reference_observation = current_observation
            outputs.append(
                CameraPoseFrame(
                    frame_id=frame.frame_id,
                    timestamp_sec=frame.timestamp_sec,
                    tracking_state=tracking_state,
                    T_world_camera=self._pose_from_rt(current_rotation, current_translation),
                )
            )

        tracked_ratio = tracked_frame_count / len(frames)
        avg_match_count = (
            sum(successful_match_counts) / len(successful_match_counts)
            if successful_match_counts
            else 0.0
        )
        avg_inlier_count = (
            sum(successful_inlier_counts) / len(successful_inlier_counts)
            if successful_inlier_counts
            else 0.0
        )
        avg_inlier_ratio = (
            sum(inlier / match for inlier, match in zip(successful_inlier_counts, successful_match_counts))
            / len(successful_inlier_counts)
            if successful_inlier_counts
            else 0.0
        )
        trajectory_extent = self._trajectory_extent(outputs)
        logs = (
            "camera_backend=opencv",
            f"frames={len(frames)}",
            f"tracked_frame_count={tracked_frame_count}",
            f"lost_frame_count={lost_frame_count}",
            f"relocalized_frame_count={relocalized_frame_count}",
            f"tracked_ratio={tracked_ratio:.6f}",
            f"avg_match_count={avg_match_count:.6f}",
            f"avg_inlier_count={avg_inlier_count:.6f}",
            f"avg_inlier_ratio={avg_inlier_ratio:.6f}",
            f"avg_translation_step={self._safe_average(success_translations):.6f}",
            f"avg_reference_gap={self._safe_average(reference_gaps):.6f}",
            f"trajectory_extent={trajectory_extent:.6f}",
            f"intrinsics_source={intrinsics_source}",
            f"intrinsics_fx={intrinsics.fx:.6f}",
            f"intrinsics_fy={intrinsics.fy:.6f}",
            f"intrinsics_cx={intrinsics.cx:.6f}",
            f"intrinsics_cy={intrinsics.cy:.6f}",
        )
        return CameraTrackingResult(
            frames=tuple(outputs),
            metrics={
                "tracked_ratio": round(tracked_ratio, 6),
                "tracked_frame_count": tracked_frame_count,
                "lost_frame_count": lost_frame_count,
                "relocalized_frame_count": relocalized_frame_count,
                "avg_match_count": round(avg_match_count, 6),
                "avg_inlier_count": round(avg_inlier_count, 6),
                "avg_inlier_ratio": round(avg_inlier_ratio, 6),
                "avg_translation_step": round(self._safe_average(success_translations), 6),
                "avg_reference_gap": round(self._safe_average(reference_gaps), 6),
                "trajectory_extent": round(trajectory_extent, 6),
            },
            logs=logs,
        )

    def _estimate_frame_pose(
        self,
        *,
        intrinsics: CameraIntrinsics,
        matcher,
        reference_observation: _FrameObservation,
        current_observation: _FrameObservation,
        fps: float,
    ) -> tuple[Any, Any, int, int, float, int] | None:
        if reference_observation.descriptors is None or current_observation.descriptors is None:
            return None
        matches = self._match_descriptors(
            matcher,
            reference_observation.descriptors,
            current_observation.descriptors,
        )
        if len(matches) < self.min_matches:
            return None

        reference_points = np.float64(
            [reference_observation.keypoints[match.queryIdx].pt for match in matches]
        )
        current_points = np.float64(
            [current_observation.keypoints[match.trainIdx].pt for match in matches]
        )
        try:
            essential_matrix, inlier_mask = cv2.findEssentialMat(
                reference_points,
                current_points,
                intrinsics.matrix(),
                method=cv2.RANSAC,
                prob=self.ransac_probability,
                threshold=self.ransac_threshold_px,
            )
        except cv2.error:
            return None
        if essential_matrix is None or inlier_mask is None:
            return None
        if essential_matrix.shape[0] > 3:
            essential_matrix = essential_matrix[:3, :]
        inlier_count = int(inlier_mask.ravel().sum())
        if inlier_count < self.min_inliers:
            return None

        try:
            recovered_count, relative_rotation, relative_translation, pose_mask = cv2.recoverPose(
                essential_matrix,
                reference_points,
                current_points,
                intrinsics.matrix(),
                mask=inlier_mask,
            )
        except cv2.error:
            return None
        final_inlier_count = int(pose_mask.ravel().sum()) if pose_mask is not None else int(recovered_count)
        if final_inlier_count < self.min_inliers:
            return None

        step_scale = max(
            current_observation.timestamp_sec - reference_observation.timestamp_sec,
            1.0 / max(fps, 1e-6),
        )
        translation_norm = float(np.linalg.norm(relative_translation))
        if translation_norm <= 1e-8:
            return None
        scaled_translation = (relative_translation / translation_norm) * step_scale
        current_rotation, current_translation = self._compose_world_camera_pose(
            reference_observation.rotation_world_camera,
            reference_observation.translation_world_camera,
            relative_rotation,
            scaled_translation,
        )
        return (
            current_rotation,
            current_translation,
            final_inlier_count,
            len(matches),
            float(np.linalg.norm(scaled_translation)),
            current_observation.frame_id - reference_observation.frame_id,
        )

    def _load_observation(
        self,
        *,
        frame_id: int,
        timestamp_sec: float,
        image_path: Path,
        orb,
    ) -> _FrameObservation:
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(
                f"Failed to load decoded frame '{image_path}'. "
                "The OpenCV camera tracker requires image files on disk."
            )
        keypoints, descriptors = orb.detectAndCompute(image, None)
        return _FrameObservation(
            frame_id=frame_id,
            timestamp_sec=timestamp_sec,
            image_path=image_path,
            keypoints=keypoints or [],
            descriptors=descriptors,
            rotation_world_camera=None,
            translation_world_camera=None,
        )

    def _match_descriptors(self, matcher, reference_descriptors, current_descriptors) -> list[Any]:
        if len(reference_descriptors) < 2 or len(current_descriptors) < 2:
            return []
        knn_matches = matcher.knnMatch(reference_descriptors, current_descriptors, k=2)
        good_matches = []
        for candidates in knn_matches:
            if len(candidates) < 2:
                continue
            first, second = candidates
            if first.distance < self.match_ratio_test * second.distance:
                good_matches.append(first)
        good_matches.sort(key=lambda match: match.distance)
        return good_matches

    def _resolve_intrinsics(
        self,
        clip: IngestedClip,
        frame,
    ) -> tuple[CameraIntrinsics, str]:
        for source_name, payload in (
            ("clip_spec", clip.spec.extra.get("camera_intrinsics")),
            ("metadata", clip.metadata.extra.get("camera_intrinsics")),
        ):
            if isinstance(payload, dict):
                try:
                    intrinsics = CameraIntrinsics(
                        fx=float(payload["fx"]),
                        fy=float(payload["fy"]),
                        cx=float(payload["cx"]),
                        cy=float(payload["cy"]),
                    )
                except KeyError as exc:  # pragma: no cover - schema validation.
                    raise ValueError(f"camera_intrinsics missing key: {exc}") from exc
                return intrinsics, source_name

        width = max(frame.width, clip.metadata.width)
        height = max(frame.height, clip.metadata.height)
        focal = self.assumed_focal_scale * max(width, height)
        return (
            CameraIntrinsics(
                fx=focal,
                fy=focal,
                cx=width / 2.0,
                cy=height / 2.0,
            ),
            "assumed_pinhole",
        )

    @staticmethod
    def _compose_world_camera_pose(
        reference_rotation,
        reference_translation,
        relative_rotation,
        relative_translation,
    ):
        # recoverPose returns the transform from reference camera to current camera.
        current_rotation = reference_rotation @ relative_rotation.T
        current_translation = (
            reference_translation - reference_rotation @ relative_rotation.T @ relative_translation
        )
        return current_rotation, current_translation

    def _pose_from_rt(self, rotation_matrix, translation_vector) -> Pose:
        quaternion_xyzw = self._rotation_matrix_to_quaternion_xyzw(rotation_matrix)
        translation = tuple(round(float(value), 6) for value in translation_vector.reshape(3))
        return Pose(translation=translation, quaternion_xyzw=quaternion_xyzw)

    @staticmethod
    def _rotation_matrix_to_quaternion_xyzw(rotation_matrix) -> tuple[float, float, float, float]:
        trace = float(np.trace(rotation_matrix))
        if trace > 0.0:
            s = 0.5 / (trace + 1.0) ** 0.5
            w = 0.25 / s
            x = (rotation_matrix[2, 1] - rotation_matrix[1, 2]) * s
            y = (rotation_matrix[0, 2] - rotation_matrix[2, 0]) * s
            z = (rotation_matrix[1, 0] - rotation_matrix[0, 1]) * s
        elif rotation_matrix[0, 0] > rotation_matrix[1, 1] and rotation_matrix[0, 0] > rotation_matrix[2, 2]:
            s = 2.0 * (1.0 + rotation_matrix[0, 0] - rotation_matrix[1, 1] - rotation_matrix[2, 2]) ** 0.5
            w = (rotation_matrix[2, 1] - rotation_matrix[1, 2]) / s
            x = 0.25 * s
            y = (rotation_matrix[0, 1] + rotation_matrix[1, 0]) / s
            z = (rotation_matrix[0, 2] + rotation_matrix[2, 0]) / s
        elif rotation_matrix[1, 1] > rotation_matrix[2, 2]:
            s = 2.0 * (1.0 + rotation_matrix[1, 1] - rotation_matrix[0, 0] - rotation_matrix[2, 2]) ** 0.5
            w = (rotation_matrix[0, 2] - rotation_matrix[2, 0]) / s
            x = (rotation_matrix[0, 1] + rotation_matrix[1, 0]) / s
            y = 0.25 * s
            z = (rotation_matrix[1, 2] + rotation_matrix[2, 1]) / s
        else:
            s = 2.0 * (1.0 + rotation_matrix[2, 2] - rotation_matrix[0, 0] - rotation_matrix[1, 1]) ** 0.5
            w = (rotation_matrix[1, 0] - rotation_matrix[0, 1]) / s
            x = (rotation_matrix[0, 2] + rotation_matrix[2, 0]) / s
            y = (rotation_matrix[1, 2] + rotation_matrix[2, 1]) / s
            z = 0.25 * s
        norm = (x * x + y * y + z * z + w * w) ** 0.5
        if norm <= 1e-12:
            return (0.0, 0.0, 0.0, 1.0)
        return (
            round(x / norm, 6),
            round(y / norm, 6),
            round(z / norm, 6),
            round(w / norm, 6),
        )

    @staticmethod
    def _trajectory_extent(frames: list[CameraPoseFrame]) -> float:
        positions = [
            frame.T_world_camera.translation
            for frame in frames
            if frame.T_world_camera is not None
        ]
        if len(positions) < 2:
            return 0.0
        extent = 0.0
        for index in range(1, len(positions)):
            dx = positions[index][0] - positions[index - 1][0]
            dy = positions[index][1] - positions[index - 1][1]
            dz = positions[index][2] - positions[index - 1][2]
            extent += float((dx * dx + dy * dy + dz * dz) ** 0.5)
        return extent

    @staticmethod
    def _safe_average(values: list[float] | list[int]) -> float:
        return float(sum(values) / len(values)) if values else 0.0

    @staticmethod
    def _ensure_runtime_dependencies() -> None:
        if cv2 is None or np is None:
            raise RuntimeError(
                "OpenCVCameraTracker requires both 'opencv-python' and 'numpy' to be installed"
            )

