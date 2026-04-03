from __future__ import annotations

from .decode import DecodedClip
from .ingest import IngestedClip
from .normalize import NormalizedOutputs
from .schemas import QCReport
from .utils import atomic_write_json, atomic_write_jsonl, atomic_write_text


class Stage1Exporter:
    def export(
        self,
        clip: IngestedClip,
        decoded_clip: DecodedClip,
        outputs: NormalizedOutputs,
        qc_report: QCReport,
        *,
        camera_logs: tuple[str, ...] = (),
        hand_logs: tuple[str, ...] = (),
    ) -> None:
        artifact_dir = clip.artifact_dir
        artifact_dir.mkdir(parents=True, exist_ok=True)
        (artifact_dir / "frames").mkdir(parents=True, exist_ok=True)
        logs_dir = artifact_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)

        metadata_payload = clip.metadata.to_dict()
        metadata_payload.setdefault("extra", {})
        metadata_payload["extra"]["decoded_frames"] = len(decoded_clip.frames)
        metadata_payload["extra"]["decoder_logs"] = list(decoded_clip.logs)

        atomic_write_json(artifact_dir / "metadata.json", metadata_payload)
        atomic_write_jsonl(
            artifact_dir / "camera_poses.jsonl",
            (frame.to_dict() for frame in outputs.camera_frames),
        )
        atomic_write_jsonl(
            artifact_dir / "hand_poses.jsonl",
            (frame.to_dict() for frame in outputs.hand_frames),
        )
        atomic_write_json(artifact_dir / "qc.json", qc_report.to_dict())
        atomic_write_text(logs_dir / "slam.log", self._render_log(camera_logs))
        atomic_write_text(logs_dir / "hand_pose.log", self._render_log(hand_logs))

    @staticmethod
    def _render_log(lines: tuple[str, ...]) -> str:
        if not lines:
            return ""
        return "\n".join(lines) + "\n"
