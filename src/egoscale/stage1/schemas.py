from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

Vector3 = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]

HAND_KEYPOINT_NAMES: tuple[str, ...] = (
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
)


class TrackingState(StrEnum):
    TRACKED = "tracked"
    LOST = "lost"
    RELOCALIZED = "relocalized"


class QCDecision(StrEnum):
    ACCEPT = "accept"
    REVIEW = "review"
    REJECT = "reject"


@dataclass(slots=True, frozen=True)
class Pose:
    translation: Vector3
    quaternion_xyzw: Quaternion

    def to_dict(self) -> dict[str, Any]:
        return {
            "translation": list(self.translation),
            "quaternion_xyzw": list(self.quaternion_xyzw),
        }


@dataclass(slots=True, frozen=True)
class Keypoint3D:
    name: str
    xyz: Vector3
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "xyz": list(self.xyz),
            "score": round(self.score, 6),
        }


@dataclass(slots=True, frozen=True)
class HandPose:
    handedness: Literal["left", "right"]
    confidence: float
    wrist_pose_cam: Pose | None
    keypoints_3d: tuple[Keypoint3D, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "handedness": self.handedness,
            "confidence": round(self.confidence, 6),
            "wrist_pose_cam": self.wrist_pose_cam.to_dict() if self.wrist_pose_cam else None,
            "keypoints_3d": [keypoint.to_dict() for keypoint in self.keypoints_3d],
        }


@dataclass(slots=True, frozen=True)
class CameraPoseFrame:
    frame_id: int
    timestamp_sec: float
    tracking_state: TrackingState
    T_world_camera: Pose | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "timestamp_sec": round(self.timestamp_sec, 6),
            "tracking_state": self.tracking_state.value,
            "T_world_camera": self.T_world_camera.to_dict() if self.T_world_camera else None,
        }


@dataclass(slots=True, frozen=True)
class HandPoseFrame:
    frame_id: int
    timestamp_sec: float
    hands: tuple[HandPose, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "timestamp_sec": round(self.timestamp_sec, 6),
            "hands": [hand.to_dict() for hand in self.hands],
        }


@dataclass(slots=True, frozen=True)
class VideoProbe:
    fps: float
    num_frames: int
    duration_sec: float
    width: int
    height: int
    codec_name: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "VideoProbe":
        return cls(
            fps=float(payload["fps"]),
            num_frames=int(payload["num_frames"]),
            duration_sec=float(payload["duration_sec"]),
            width=int(payload["width"]),
            height=int(payload["height"]),
            codec_name=payload.get("codec_name"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "fps": round(self.fps, 6),
            "num_frames": self.num_frames,
            "duration_sec": round(self.duration_sec, 6),
            "width": self.width,
            "height": self.height,
            "codec_name": self.codec_name,
        }


@dataclass(slots=True)
class ClipMetadata:
    clip_id: str
    video_path: str
    input_fingerprint: str
    fps: float
    num_frames: int
    duration_sec: float
    width: int
    height: int
    codec_name: str | None
    sample_strategy: str
    processing_version: str
    created_at_utc: str
    dataset_name: str | None = None
    task_label: str | None = None
    language_label: str | None = None
    capture_batch: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "clip_id": self.clip_id,
            "video_path": self.video_path,
            "input_fingerprint": self.input_fingerprint,
            "fps": round(self.fps, 6),
            "num_frames": self.num_frames,
            "duration_sec": round(self.duration_sec, 6),
            "width": self.width,
            "height": self.height,
            "codec_name": self.codec_name,
            "sample_strategy": self.sample_strategy,
            "processing_version": self.processing_version,
            "created_at_utc": self.created_at_utc,
            "dataset_name": self.dataset_name,
            "task_label": self.task_label,
            "language_label": self.language_label,
            "capture_batch": self.capture_batch,
        }
        if self.extra:
            payload["extra"] = self.extra
        return payload


@dataclass(slots=True, frozen=True)
class QCReport:
    decision: QCDecision
    reasons: tuple[str, ...]
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "reasons": list(self.reasons),
            "metrics": self.metrics,
        }
