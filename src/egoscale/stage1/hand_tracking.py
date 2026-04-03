from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .decode import DecodedClip
from .ingest import IngestedClip
from .schemas import HAND_KEYPOINT_NAMES, HandPose, HandPoseFrame, Keypoint3D, Pose

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - validated at runtime in the tracker.
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]


@dataclass(slots=True)
class HandTrackingResult:
    frames: tuple[HandPoseFrame, ...]
    metrics: dict[str, Any] = field(default_factory=dict)
    logs: tuple[str, ...] = ()


class HandTracker(Protocol):
    def track(self, decoded_clip: DecodedClip, clip: IngestedClip) -> HandTrackingResult:
        ...


@dataclass(slots=True, frozen=True)
class _PinholeIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


class OpenCVHandTracker:
    def __init__(
        self,
        *,
        min_area_ratio: float = 0.01,
        max_hands: int = 2,
        blur_kernel_size: int = 5,
        morphology_kernel_size: int = 5,
    ) -> None:
        self.min_area_ratio = min_area_ratio
        self.max_hands = max_hands
        self.blur_kernel_size = blur_kernel_size
        self.morphology_kernel_size = morphology_kernel_size

    def track(self, decoded_clip: DecodedClip, clip: IngestedClip) -> HandTrackingResult:
        self._ensure_runtime_dependencies()
        if not decoded_clip.frames:
            return HandTrackingResult(
                frames=(),
                metrics={
                    "detection_recall": 0.0,
                    "avg_hand_count_per_frame": 0.0,
                    "avg_confidence": 0.0,
                },
                logs=("hand_backend=opencv", "frames=0"),
            )

        intrinsics = self._resolve_intrinsics(clip, decoded_clip.frames[0])
        output_frames: list[HandPoseFrame] = []
        total_detected_frames = 0
        total_hand_count = 0
        confidence_sum = 0.0
        confidence_count = 0

        for frame in decoded_clip.frames:
            image = cv2.imread(str(frame.image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(
                    f"Failed to load decoded frame '{frame.image_path}'. "
                    "The OpenCV hand tracker requires image files on disk."
                )
            hands = self._detect_hands(image=image, intrinsics=intrinsics)
            if hands:
                total_detected_frames += 1
                total_hand_count += len(hands)
                for hand in hands:
                    confidence_sum += hand.confidence
                    confidence_count += 1
            output_frames.append(
                HandPoseFrame(
                    frame_id=frame.frame_id,
                    timestamp_sec=frame.timestamp_sec,
                    hands=tuple(sorted(hands, key=lambda hand: hand.handedness)),
                )
            )

        detection_recall = total_detected_frames / len(decoded_clip.frames)
        avg_hand_count_per_frame = total_hand_count / len(decoded_clip.frames)
        avg_confidence = confidence_sum / confidence_count if confidence_count else 0.0
        return HandTrackingResult(
            frames=tuple(output_frames),
            metrics={
                "detection_recall": round(detection_recall, 6),
                "avg_hand_count_per_frame": round(avg_hand_count_per_frame, 6),
                "avg_confidence": round(avg_confidence, 6),
            },
            logs=(
                "hand_backend=opencv",
                f"frames={len(decoded_clip.frames)}",
                f"detection_recall={detection_recall:.6f}",
                f"avg_hand_count_per_frame={avg_hand_count_per_frame:.6f}",
                f"avg_confidence={avg_confidence:.6f}",
            ),
        )

    def _detect_hands(self, *, image, intrinsics: _PinholeIntrinsics) -> list[HandPose]:
        height, width = image.shape[:2]
        mask = self._segment_skin(image)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = max(300.0, self.min_area_ratio * width * height)
        contours = [
            contour
            for contour in contours
            if cv2.contourArea(contour) >= min_area
        ]
        contours.sort(key=cv2.contourArea, reverse=True)

        hands: list[HandPose] = []
        for contour in contours[: self.max_hands]:
            hand = self._build_hand(contour=contour, intrinsics=intrinsics, image_width=width, image_height=height)
            if hand is not None:
                hands.append(hand)
        return hands

    def _segment_skin(self, image):
        blurred = cv2.GaussianBlur(
            image,
            (self.blur_kernel_size, self.blur_kernel_size),
            0,
        )
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)

        hsv_mask = cv2.inRange(hsv, (0, 30, 60), (25, 180, 255))
        hsv_mask |= cv2.inRange(hsv, (170, 30, 60), (180, 180, 255))
        ycrcb_mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
        mask = cv2.bitwise_and(hsv_mask, ycrcb_mask)

        kernel = np.ones(
            (self.morphology_kernel_size, self.morphology_kernel_size),
            dtype=np.uint8,
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask

    def _build_hand(
        self,
        *,
        contour,
        intrinsics: _PinholeIntrinsics,
        image_width: int,
        image_height: int,
    ) -> HandPose | None:
        area = float(cv2.contourArea(contour))
        if area <= 0.0:
            return None
        moments = cv2.moments(contour)
        if abs(moments["m00"]) <= 1e-8:
            return None
        centroid = np.array(
            [
                moments["m10"] / moments["m00"],
                moments["m01"] / moments["m00"],
            ],
            dtype=np.float64,
        )
        contour_points = contour.reshape(-1, 2).astype(np.float64)
        wrist_2d = self._estimate_wrist_point(contour_points)
        fingertip_points = self._estimate_fingertips(contour_points, centroid)
        handedness = "left" if centroid[0] < image_width / 2.0 else "right"
        finger_order = fingertip_points if handedness == "right" else list(reversed(fingertip_points))

        keypoint_pixels = self._build_keypoint_pixels(wrist_2d, centroid, finger_order)
        if len(keypoint_pixels) != len(HAND_KEYPOINT_NAMES):
            return None

        confidence = self._estimate_confidence(contour, area, image_width, image_height)
        keypoints_3d = tuple(
            Keypoint3D(
                name=name,
                xyz=self._pixel_to_camera_xyz(
                    pixel=pixel,
                    intrinsics=intrinsics,
                    depth=self._estimate_depth(area, image_width, image_height, name),
                ),
                score=max(0.5, round(confidence - index * 0.01, 6)),
            )
            for index, (name, pixel) in enumerate(zip(HAND_KEYPOINT_NAMES, keypoint_pixels))
        )
        wrist_pose = Pose(
            translation=keypoints_3d[0].xyz,
            quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
        )
        return HandPose(
            handedness=handedness,  # type: ignore[arg-type]
            confidence=confidence,
            wrist_pose_cam=wrist_pose,
            keypoints_3d=keypoints_3d,
        )

    @staticmethod
    def _estimate_wrist_point(contour_points) -> Any:
        wrist_index = int(np.argmax(contour_points[:, 1]))
        return contour_points[wrist_index]

    @staticmethod
    def _estimate_fingertips(contour_points, centroid) -> list[Any]:
        fingertip_candidates = contour_points[contour_points[:, 1] <= centroid[1]]
        if len(fingertip_candidates) < 5:
            fingertip_candidates = contour_points
        sorted_by_x = fingertip_candidates[np.argsort(fingertip_candidates[:, 0])]
        groups = np.array_split(sorted_by_x, 5)
        fingertip_points: list[Any] = []
        for group in groups:
            if len(group) == 0:
                fingertip_points.append(centroid.copy())
                continue
            topmost_index = int(np.argmin(group[:, 1]))
            fingertip_points.append(group[topmost_index])
        return fingertip_points

    @staticmethod
    def _build_keypoint_pixels(wrist_2d, centroid, fingertip_points) -> list[tuple[float, float]]:
        keypoints: list[tuple[float, float]] = [
            (float(wrist_2d[0]), float(wrist_2d[1])),
        ]
        for finger_index, tip in enumerate(fingertip_points):
            tip = np.asarray(tip, dtype=np.float64)
            if finger_index == 0:
                ratios = (0.25, 0.45, 0.7, 1.0)
            else:
                ratios = (0.2, 0.45, 0.72, 1.0)
            for ratio in ratios:
                point = centroid + (tip - centroid) * ratio
                keypoints.append((float(point[0]), float(point[1])))
        return keypoints

    @staticmethod
    def _estimate_confidence(contour, area: float, image_width: int, image_height: int) -> float:
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))
        solidity = area / hull_area if hull_area > 1e-8 else 0.0
        x, y, w, h = cv2.boundingRect(contour)
        coverage = area / max(1.0, float(w * h))
        relative_area = area / float(image_width * image_height)
        confidence = 0.45 * min(1.0, relative_area / 0.08) + 0.35 * solidity + 0.20 * coverage
        return max(0.5, min(0.99, round(confidence, 6)))

    @staticmethod
    def _estimate_depth(area: float, image_width: int, image_height: int, name: str) -> float:
        relative_area = max(area / float(image_width * image_height), 1e-6)
        palm_depth = 0.35 / math.sqrt(relative_area)
        if name == "wrist":
            depth = palm_depth * 1.05
        elif name.endswith("_tip"):
            depth = palm_depth * 0.95
        else:
            depth = palm_depth
        return round(float(max(0.2, min(1.5, depth))), 6)

    @staticmethod
    def _pixel_to_camera_xyz(
        *,
        pixel: tuple[float, float] | Any,
        intrinsics: _PinholeIntrinsics,
        depth: float,
    ) -> tuple[float, float, float]:
        u = float(pixel[0])
        v = float(pixel[1])
        x = (u - intrinsics.cx) / intrinsics.fx * depth
        y = (v - intrinsics.cy) / intrinsics.fy * depth
        return (round(x, 6), round(y, 6), round(depth, 6))

    @staticmethod
    def _resolve_intrinsics(clip: IngestedClip, frame) -> _PinholeIntrinsics:
        for payload in (
            clip.spec.extra.get("camera_intrinsics"),
            clip.metadata.extra.get("camera_intrinsics"),
        ):
            if isinstance(payload, dict):
                return _PinholeIntrinsics(
                    fx=float(payload["fx"]),
                    fy=float(payload["fy"]),
                    cx=float(payload["cx"]),
                    cy=float(payload["cy"]),
                )
        focal = 1.2 * max(frame.width, frame.height)
        return _PinholeIntrinsics(
            fx=focal,
            fy=focal,
            cx=frame.width / 2.0,
            cy=frame.height / 2.0,
        )

    @staticmethod
    def _ensure_runtime_dependencies() -> None:
        if cv2 is None or np is None:
            raise RuntimeError(
                "OpenCVHandTracker requires both 'opencv-python' and 'numpy' to be installed"
            )
