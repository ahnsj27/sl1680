import time
from typing import Callable

from decoupled_alert_pipeline import AlertRecord, DecoupledAlertController
from llm_reporter import AlertContext, EventLlmReporter
from pipeline_core import HybridControlPipeline


class IntegratedElevatorBridge:
    def __init__(
        self,
        snapshot_dir: str = "./snapshots",
        events_path: str = "./events.jsonl",
        reports_path: str = "./llm_reports.jsonl",
        on_realtime_alert: Callable[[AlertRecord], None] | None = None,
    ):
        self.reporter = EventLlmReporter(reports_path=reports_path)
        self.core = HybridControlPipeline(snapshot_dir=snapshot_dir)
        self.core.running = False

        self.latest_frames: list[bytes] = []
        self.controller = DecoupledAlertController(
            snapshot_dir=snapshot_dir,
            events_path=events_path,
            reports_path=reports_path,
            after_delay_sec=0.7,
            snapshot_cooldown_sec=4.0,
            llm_cooldown_sec=15.0,
            on_realtime_alert=on_realtime_alert,
            frame_provider=self._get_latest_frame_bytes,
        )

        self.controller._build_prompt = self._build_reporter_prompt  # type: ignore[method-assign]
        self.controller._parse_and_finalize_text = self._parse_reporter_summary  # type: ignore[method-assign]

    def _get_latest_frame_bytes(self) -> bytes | None:
        if not self.latest_frames:
            return None
        return self.latest_frames[-1]

    def _get_before_now_frames(self) -> tuple[bytes | None, bytes | None]:
        if not self.latest_frames:
            return None, None
        now_jpg = self.latest_frames[-1]
        before_jpg = self.latest_frames[-6] if len(self.latest_frames) >= 6 else self.latest_frames[0]
        return before_jpg, now_jpg

    def _build_reporter_prompt(self, rec: AlertRecord) -> str:
        ctx = AlertContext(
            event_type=rec.event_type,
            detail=rec.detail,
            person_count=rec.person_count,
            snapshots=rec.snapshots,
            timestamp=rec.ts_epoch,
        )
        return self.reporter.build_prompt(ctx)

    def _parse_reporter_summary(self, raw_body: str, fallback_text: str) -> str:
        extracted = self.reporter._extract_summary(raw_body)
        if not extracted or extracted == "빈 응답":
            return fallback_text
        if extracted[-1] not in ".!?":
            last_punct = max(extracted.rfind("."), extracted.rfind("!"), extracted.rfind("?"))
            if last_punct != -1 and last_punct >= len(extracted) // 3:
                extracted = extracted[: last_punct + 1].strip()
            else:
                extracted = extracted + "."
        return extracted

    def push_frame_jpeg(self, jpg_bytes: bytes) -> None:
        self.latest_frames.append(jpg_bytes)
        if len(self.latest_frames) > 30:
            del self.latest_frames[:-30]

    def emit_event(self, event_type: str, detail: str, person_count: int) -> AlertRecord | None:
        before_jpg, now_jpg = self._get_before_now_frames()
        return self.controller.trigger_realtime_event(
            event_type=event_type,
            detail=detail,
            person_count=person_count,
            before_jpg=before_jpg,
            now_jpg=now_jpg,
        )

    def evaluate_fight_from_core(self) -> AlertRecord | None:
        now = time.time()
        persons = self.core.latest_persons
        ok, reason = self.core._fuse_fight(persons, now)
        if not ok:
            return None
        with self.core.lock:
            first_trigger = now >= self.core.fight_hold_until
            self.core.fight_hold_until = now + 2.5
        if not first_trigger:
            return None
        return self.emit_event("FIGHT", reason, len(persons))

    def stop(self) -> None:
        self.core.stop()
        self.controller.stop()
