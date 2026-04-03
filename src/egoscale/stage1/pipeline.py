from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .camera_tracking import CameraTracker, OpenCVCameraTracker
from .config import Stage1Config
from .decode import DecodedClip, FFmpegFrameDecoder, FrameDecoder
from .exporter import Stage1Exporter
from .hand_tracking import HandTracker, OpenCVHandTracker
from .ingest import ClipSpec, FfprobeMetadataReader, MetadataReader, Stage1Ingestor
from .normalize import ResultNormalizer
from .qc import QualityEvaluator
from .schemas import QCDecision
from .utils import load_json


@dataclass(slots=True, frozen=True)
class Stage1RunResult:
    clip_id: str
    artifact_dir: Path
    decision: QCDecision | None
    skipped: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "clip_id": self.clip_id,
            "artifact_dir": str(self.artifact_dir),
            "decision": self.decision.value if self.decision else None,
            "skipped": self.skipped,
            "error": self.error,
        }


class Stage1Pipeline:
    def __init__(
        self,
        *,
        config: Stage1Config,
        metadata_reader: MetadataReader,
        decoder: FrameDecoder,
        camera_tracker: CameraTracker,
        hand_tracker: HandTracker,
        normalizer: ResultNormalizer | None = None,
        quality_evaluator: QualityEvaluator | None = None,
        exporter: Stage1Exporter | None = None,
    ) -> None:
        self.config = config
        self.ingestor = Stage1Ingestor(metadata_reader)
        self.decoder = decoder
        self.camera_tracker = camera_tracker
        self.hand_tracker = hand_tracker
        self.normalizer = normalizer or ResultNormalizer()
        self.quality_evaluator = quality_evaluator or QualityEvaluator()
        self.exporter = exporter or Stage1Exporter()

    def run(self, spec: ClipSpec) -> Stage1RunResult:
        clip = self.ingestor.prepare(spec, self.config)
        reusable_decision = self._load_reusable_decision(clip.artifact_dir, clip.metadata)
        if reusable_decision is not None and not self.config.overwrite:
            return Stage1RunResult(
                clip_id=clip.metadata.clip_id,
                artifact_dir=clip.artifact_dir,
                decision=reusable_decision,
                skipped=True,
            )

        decoded_clip = self.decoder.decode(clip, self.config)
        self._sync_metadata_with_decode(clip, decoded_clip)
        camera_result = self.camera_tracker.track(decoded_clip, clip)
        hand_result = self.hand_tracker.track(decoded_clip, clip)
        outputs = self.normalizer.normalize(decoded_clip, camera_result, hand_result)
        qc_report = self.quality_evaluator.evaluate(outputs, self.config.qc)
        self.exporter.export(
            clip,
            decoded_clip,
            outputs,
            qc_report,
            camera_logs=camera_result.logs,
            hand_logs=hand_result.logs,
        )
        return Stage1RunResult(
            clip_id=clip.metadata.clip_id,
            artifact_dir=clip.artifact_dir,
            decision=qc_report.decision,
        )

    def run_batch(
        self,
        specs: Iterable[ClipSpec],
        *,
        continue_on_error: bool = True,
    ) -> list[Stage1RunResult]:
        results: list[Stage1RunResult] = []
        for spec in specs:
            try:
                results.append(self.run(spec))
            except Exception as exc:
                failed_clip_id = spec.clip_id or spec.video_path.stem
                result = Stage1RunResult(
                    clip_id=failed_clip_id,
                    artifact_dir=self.config.resolved_artifacts_root() / failed_clip_id,
                    decision=None,
                    error=str(exc),
                )
                results.append(result)
                if not continue_on_error:
                    raise
        return results

    def _load_reusable_decision(self, artifact_dir, metadata) -> QCDecision | None:
        if not self.config.skip_if_completed:
            return None
        required_files = (
            artifact_dir / "metadata.json",
            artifact_dir / "camera_poses.jsonl",
            artifact_dir / "hand_poses.jsonl",
            artifact_dir / "qc.json",
            artifact_dir / "logs" / "slam.log",
            artifact_dir / "logs" / "hand_pose.log",
        )
        if not all(path.exists() for path in required_files):
            return None
        existing_metadata = load_json(artifact_dir / "metadata.json")
        if existing_metadata.get("input_fingerprint") != metadata.input_fingerprint:
            return None
        if existing_metadata.get("processing_version") != metadata.processing_version:
            return None
        qc_payload = load_json(artifact_dir / "qc.json")
        return QCDecision(qc_payload["decision"])

    @staticmethod
    def _sync_metadata_with_decode(clip, decoded_clip: DecodedClip) -> None:
        if len(decoded_clip.frames) == clip.metadata.num_frames:
            return
        clip.metadata.num_frames = len(decoded_clip.frames)
        if clip.metadata.fps > 0:
            clip.metadata.duration_sec = round(len(decoded_clip.frames) / clip.metadata.fps, 6)


def build_default_pipeline(
    config: Stage1Config | None = None,
) -> Stage1Pipeline:
    config = config or Stage1Config()
    return Stage1Pipeline(
        config=config,
        metadata_reader=FfprobeMetadataReader(),
        decoder=FFmpegFrameDecoder(),
        camera_tracker=OpenCVCameraTracker(),
        hand_tracker=OpenCVHandTracker(),
    )
