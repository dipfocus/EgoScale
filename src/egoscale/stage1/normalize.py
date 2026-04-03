from __future__ import annotations

from dataclasses import dataclass

from .camera_tracking import CameraTrackingResult
from .decode import DecodedClip
from .hand_tracking import HandTrackingResult
from .schemas import CameraPoseFrame, HandPose, HandPoseFrame, Keypoint3D, TrackingState


@dataclass(slots=True, frozen=True)
class NormalizedOutputs:
    camera_frames: tuple[CameraPoseFrame, ...]
    hand_frames: tuple[HandPoseFrame, ...]


class ResultNormalizer:
    def normalize(
        self,
        decoded_clip: DecodedClip,
        camera_result: CameraTrackingResult,
        hand_result: HandTrackingResult,
    ) -> NormalizedOutputs:
        camera_by_frame = {frame.frame_id: frame for frame in camera_result.frames}
        hands_by_frame = {frame.frame_id: frame for frame in hand_result.frames}

        camera_frames: list[CameraPoseFrame] = []
        hand_frames: list[HandPoseFrame] = []
        for decoded_frame in decoded_clip.frames:
            camera_frame = camera_by_frame.get(decoded_frame.frame_id)
            if camera_frame is None:
                camera_frames.append(
                    CameraPoseFrame(
                        frame_id=decoded_frame.frame_id,
                        timestamp_sec=decoded_frame.timestamp_sec,
                        tracking_state=TrackingState.LOST,
                        T_world_camera=None,
                    )
                )
            else:
                camera_frames.append(
                    CameraPoseFrame(
                        frame_id=decoded_frame.frame_id,
                        timestamp_sec=decoded_frame.timestamp_sec,
                        tracking_state=TrackingState(camera_frame.tracking_state),
                        T_world_camera=camera_frame.T_world_camera,
                    )
                )

            hand_frame = hands_by_frame.get(decoded_frame.frame_id)
            hands = (
                tuple(self._normalize_hand(hand) for hand in hand_frame.hands)
                if hand_frame is not None
                else ()
            )
            hand_frames.append(
                HandPoseFrame(
                    frame_id=decoded_frame.frame_id,
                    timestamp_sec=decoded_frame.timestamp_sec,
                    hands=hands,
                )
            )

        return NormalizedOutputs(
            camera_frames=tuple(camera_frames),
            hand_frames=tuple(hand_frames),
        )

    def _normalize_hand(self, hand: HandPose) -> HandPose:
        return HandPose(
            handedness=hand.handedness,
            confidence=min(1.0, max(0.0, hand.confidence)),
            wrist_pose_cam=hand.wrist_pose_cam,
            keypoints_3d=tuple(self._normalize_keypoint(keypoint) for keypoint in hand.keypoints_3d),
        )

    @staticmethod
    def _normalize_keypoint(keypoint: Keypoint3D) -> Keypoint3D:
        return Keypoint3D(
            name=keypoint.name,
            xyz=keypoint.xyz,
            score=min(1.0, max(0.0, keypoint.score)),
        )
