from __future__ import annotations

import math
from collections import Counter

from .config import QCThresholds
from .normalize import NormalizedOutputs
from .schemas import QCDecision, QCReport, TrackingState


class QualityEvaluator:
    def evaluate(
        self,
        outputs: NormalizedOutputs,
        thresholds: QCThresholds,
    ) -> QCReport:
        camera_metrics = self._camera_metrics(outputs)
        hand_metrics = self._hand_metrics(outputs)
        reasons: list[str] = []
        decision = QCDecision.ACCEPT

        tracked_ratio = camera_metrics["tracked_ratio"]
        if tracked_ratio <= 0.0:
            decision = QCDecision.REJECT
            reasons.append("camera tracking missing for all frames")
        elif tracked_ratio < thresholds.min_camera_tracked_ratio:
            decision = self._escalate(
                decision,
                QCDecision.REJECT
                if tracked_ratio < thresholds.min_camera_tracked_ratio * 0.5
                else QCDecision.REVIEW,
            )
            reasons.append(
                "camera tracked ratio below threshold: "
                f"{tracked_ratio:.3f} < {thresholds.min_camera_tracked_ratio:.3f}"
            )

        primary_confidence = hand_metrics["primary_hand_avg_confidence"]
        if primary_confidence is None:
            decision = self._escalate(decision, QCDecision.REJECT)
            reasons.append("no hand detections available")
        elif primary_confidence < thresholds.min_primary_hand_confidence:
            decision = self._escalate(
                decision,
                QCDecision.REJECT
                if primary_confidence < thresholds.min_primary_hand_confidence * 0.5
                else QCDecision.REVIEW,
            )
            reasons.append(
                "primary hand confidence below threshold: "
                f"{primary_confidence:.3f} < {thresholds.min_primary_hand_confidence:.3f}"
            )

        longest_missing = hand_metrics["primary_hand_longest_missing_streak"]
        if longest_missing >= thresholds.max_consecutive_missing_frames:
            decision = self._escalate(
                decision,
                QCDecision.REJECT
                if longest_missing >= thresholds.max_consecutive_missing_frames * 2
                else QCDecision.REVIEW,
            )
            reasons.append(
                "primary hand missing streak above threshold: "
                f"{longest_missing} >= {thresholds.max_consecutive_missing_frames}"
            )

        return QCReport(
            decision=decision,
            reasons=tuple(reasons),
            metrics={
                "camera": camera_metrics,
                "hand": hand_metrics,
            },
        )

    @staticmethod
    def _escalate(current: QCDecision, incoming: QCDecision) -> QCDecision:
        order = {
            QCDecision.ACCEPT: 0,
            QCDecision.REVIEW: 1,
            QCDecision.REJECT: 2,
        }
        return incoming if order[incoming] > order[current] else current

    def _camera_metrics(self, outputs: NormalizedOutputs) -> dict[str, float | int]:
        frames = outputs.camera_frames
        tracked_states = {TrackingState.TRACKED, TrackingState.RELOCALIZED}
        tracked_count = sum(frame.tracking_state in tracked_states for frame in frames)
        tracked_ratio = tracked_count / len(frames) if frames else 0.0

        longest_lost_streak = 0
        current_lost_streak = 0
        positions: list[tuple[float, float, float]] = []
        timestamps: list[float] = []
        for frame in frames:
            if frame.tracking_state == TrackingState.LOST or frame.T_world_camera is None:
                current_lost_streak += 1
                longest_lost_streak = max(longest_lost_streak, current_lost_streak)
                continue
            current_lost_streak = 0
            positions.append(frame.T_world_camera.translation)
            timestamps.append(frame.timestamp_sec)

        velocities = self._pairwise_norms(positions, timestamps)
        accelerations = self._pairwise_norms(
            [(velocity, 0.0, 0.0) for velocity in velocities],
            timestamps[1:],
        )
        return {
            "tracked_ratio": round(tracked_ratio, 6),
            "longest_lost_streak": longest_lost_streak,
            "velocity_outlier_count": self._count_outliers(velocities),
            "acceleration_outlier_count": self._count_outliers(accelerations),
        }

    def _hand_metrics(self, outputs: NormalizedOutputs) -> dict[str, float | int | str | None]:
        frames = outputs.hand_frames
        total_frames = len(frames)
        presence = Counter[str]()
        confidence_sum = Counter[str]()
        confidence_count = Counter[str]()
        for frame in frames:
            for hand in frame.hands:
                presence[hand.handedness] += 1
                confidence_sum[hand.handedness] += hand.confidence
                confidence_count[hand.handedness] += 1

        primary_handedness = presence.most_common(1)[0][0] if presence else None
        detection_recall = presence[primary_handedness] / total_frames if primary_handedness else 0.0
        avg_confidence = (
            confidence_sum[primary_handedness] / confidence_count[primary_handedness]
            if primary_handedness and confidence_count[primary_handedness]
            else None
        )
        longest_missing = self._primary_missing_streak(frames, primary_handedness)
        jitter = self._primary_wrist_jitter(frames, primary_handedness)
        return {
            "primary_handedness": primary_handedness,
            "detection_recall": round(detection_recall, 6),
            "primary_hand_avg_confidence": round(avg_confidence, 6)
            if avg_confidence is not None
            else None,
            "primary_hand_longest_missing_streak": longest_missing,
            "hand_id_switch_count": self._count_id_switches(frames),
            "primary_hand_jitter": round(jitter, 6) if jitter is not None else None,
        }

    @staticmethod
    def _pairwise_norms(
        positions: list[tuple[float, float, float]],
        timestamps: list[float],
    ) -> list[float]:
        norms: list[float] = []
        for index in range(1, len(positions)):
            dt = timestamps[index] - timestamps[index - 1]
            if dt <= 0:
                continue
            dx = positions[index][0] - positions[index - 1][0]
            dy = positions[index][1] - positions[index - 1][1]
            dz = positions[index][2] - positions[index - 1][2]
            norms.append(math.sqrt(dx * dx + dy * dy + dz * dz) / dt)
        return norms

    @staticmethod
    def _count_outliers(values: list[float]) -> int:
        if len(values) < 3:
            return 0
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        std = math.sqrt(variance)
        if std == 0:
            return 0
        threshold = mean + 3 * std
        return sum(value > threshold for value in values)

    @staticmethod
    def _primary_missing_streak(frames, primary_handedness: str | None) -> int:
        if primary_handedness is None:
            return len(frames)
        longest = 0
        current = 0
        for frame in frames:
            has_primary = any(hand.handedness == primary_handedness for hand in frame.hands)
            if has_primary:
                current = 0
            else:
                current += 1
                longest = max(longest, current)
        return longest

    @staticmethod
    def _count_id_switches(frames) -> int:
        previous: tuple[str, ...] | None = None
        switch_count = 0
        for frame in frames:
            current = tuple(hand.handedness for hand in frame.hands)
            if previous is not None and len(previous) == len(current) == 2:
                if previous != current and set(previous) == set(current):
                    switch_count += 1
            previous = current
        return switch_count

    @staticmethod
    def _primary_wrist_jitter(frames, primary_handedness: str | None) -> float | None:
        if primary_handedness is None:
            return None
        previous = None
        deltas: list[float] = []
        for frame in frames:
            hand = next((hand for hand in frame.hands if hand.handedness == primary_handedness), None)
            if hand is None or hand.wrist_pose_cam is None:
                continue
            current = hand.wrist_pose_cam.translation
            if previous is not None:
                dx = current[0] - previous[0]
                dy = current[1] - previous[1]
                dz = current[2] - previous[2]
                deltas.append(math.sqrt(dx * dx + dy * dy + dz * dz))
            previous = current
        if not deltas:
            return None
        return sum(deltas) / len(deltas)
