import json
import os
import queue
import threading
import time
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Callable

LLM_HOST = os.environ.get("ELEVATOR_LLM_HOST", "127.0.0.1")
LLM_PORT = int(os.environ.get("ELEVATOR_LLM_PORT", "8080"))
LLM_ENDPOINT = "/api/chat"


@dataclass
class AlertRecord:
    event_id: str
    timestamp: str
    ts_epoch: float
    event_type: str
    detail: str
    person_count: int
    snapshots: list[str] = field(default_factory=list)


class DecoupledAlertController:
    def __init__(
        self,
        snapshot_dir: str = "./snapshots",
        events_path: str = "./events.jsonl",
        reports_path: str = "./llm_reports.jsonl",
        after_delay_sec: float = 0.7,
        snapshot_cooldown_sec: float = 4.0,
        llm_cooldown_sec: float = 15.0,
        llm_timeout_sec: float = 30.0,
        max_tokens: int = 128,
        on_realtime_alert: Callable[[AlertRecord], None] | None = None,
        on_llm_report: Callable[[dict], None] | None = None,
        frame_provider: Callable[[], bytes | None] | None = None,
    ):
        self.snapshot_dir = snapshot_dir
        self.events_path = events_path
        self.reports_path = reports_path
        self.after_delay_sec = after_delay_sec
        self.snapshot_cooldown_sec = snapshot_cooldown_sec
        self.llm_cooldown_sec = llm_cooldown_sec
        self.llm_timeout_sec = llm_timeout_sec
        self.max_tokens = max_tokens
        self.on_realtime_alert = on_realtime_alert
        self.on_llm_report = on_llm_report
        self.frame_provider = frame_provider

        self.llm_url = f"http://{LLM_HOST}:{LLM_PORT}{LLM_ENDPOINT}"
        self._state_lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._llm_busy = False

        self._last_snap_at: dict[str, float] = {}
        self._last_llm_at: dict[str, float] = {}
        self._llm_queue: queue.Queue[AlertRecord] = queue.Queue(maxsize=8)
        self._running = threading.Event()
        self._running.set()

        os.makedirs(self.snapshot_dir, exist_ok=True)
        for p in (self.events_path, self.reports_path):
            parent = os.path.dirname(os.path.abspath(p))
            if parent:
                os.makedirs(parent, exist_ok=True)

        self._llm_thread = threading.Thread(target=self._llm_worker_loop, daemon=True)
        self._llm_thread.start()

    def _write_jpeg_if_present(self, filename: str, jpg_bytes: bytes | None) -> str | None:
        if not jpg_bytes:
            return None
        full_path = os.path.join(self.snapshot_dir, filename)
        with open(full_path, "wb") as f:
            f.write(jpg_bytes)
        return filename

    def _append_jsonl(self, path: str, payload: dict) -> None:
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._io_lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()

    def trigger_realtime_event(
        self,
        event_type: str,
        detail: str,
        person_count: int,
        before_jpg: bytes | None = None,
        now_jpg: bytes | None = None,
    ) -> AlertRecord | None:
        ev = event_type.upper()
        now = time.time()

        with self._state_lock:
            if now - self._last_snap_at.get(ev, 0.0) < self.snapshot_cooldown_sec:
                return None
            self._last_snap_at[ev] = now

        ts_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))
        ts_tag = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
        event_id = f"{ts_tag}_{ev}_{uuid.uuid4().hex[:6]}"

        saved_snaps: list[str] = []
        for tag, raw in (("before", before_jpg), ("now", now_jpg)):
            fname = f"{ts_tag}_{ev}_{tag}.jpg"
            if self._write_jpeg_if_present(fname, raw):
                saved_snaps.append(fname)

        record = AlertRecord(
            event_id=event_id,
            timestamp=ts_str,
            ts_epoch=now,
            event_type=ev,
            detail=detail,
            person_count=int(person_count),
            snapshots=saved_snaps,
        )

        self._append_jsonl(
            self.events_path,
            {
                "event_id": record.event_id,
                "timestamp": record.timestamp,
                "event_type": record.event_type,
                "detail": record.detail,
                "person_count": record.person_count,
                "snapshots": record.snapshots,
                "llm_status": "pending_after_snapshot",
            },
        )

        if self.on_realtime_alert:
            try:
                self.on_realtime_alert(record)
            except Exception:
                pass

        threading.Thread(
            target=self._capture_after_and_enqueue_llm,
            args=(record, ts_tag),
            daemon=True,
        ).start()
        return record

    def _capture_after_and_enqueue_llm(self, record: AlertRecord, ts_tag: str) -> None:
        if self.after_delay_sec > 0:
            time.sleep(self.after_delay_sec)

        after_jpg = self.frame_provider() if self.frame_provider else None
        after_name = f"{ts_tag}_{record.event_type}_after.jpg"
        if self._write_jpeg_if_present(after_name, after_jpg):
            record.snapshots.append(after_name)

        now = time.time()
        with self._state_lock:
            if now - self._last_llm_at.get(record.event_type, 0.0) < self.llm_cooldown_sec:
                return
            self._last_llm_at[record.event_type] = now

        if self._llm_queue.full():
            try:
                self._llm_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._llm_queue.put_nowait(record)
        except queue.Full:
            pass

    def _build_prompt(self, rec: AlertRecord) -> str:
        snaps = ", ".join(rec.snapshots) if rec.snapshots else "없음"
        action_hint = {
            "FIGHT": "상황 모니터링 강화 및 비상통화·관리실 개입 조치를 제시하세요.",
            "SCREAM": "즉시 비상통화 응답 및 현장 안전 확인 조치를 제시하세요.",
            "HELP": "즉시 비상통화 연결 및 현장 지원·출동 조치를 제시하세요.",
        }.get(rec.event_type, "현장 상황 확인 및 안전 조치를 제시하세요.")

        return (
            "입력 사실만 바탕으로 상황 요약 1문장과 권장 조치 1문장을 합쳐 "
            "마침표(.)로 끝나는 완결된 한국어 2문장으로만 작성하세요.\n"
            f"- 이벤트: {rec.event_type}\n"
            f"- 시각: {rec.timestamp}\n"
            f"- 인원: {rec.person_count}명\n"
            f"- 판별근거: {rec.detail}\n"
            f"- 스냅샷: {snaps}\n"
            f"- 조치기준: {action_hint}"
        )

    @staticmethod
    def _parse_and_finalize_text(raw_body: str, fallback_text: str) -> str:
        text = (raw_body or "").strip()
        parsed = ""

        if "data:" in text:
            chunks: list[str] = []
            for line in text.splitlines():
                s = line.strip()
                if not s.startswith("data:"):
                    continue
                body = s[5:].strip()
                if not body or body == "[DONE]":
                    continue
                try:
                    obj = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict) and isinstance(obj.get("delta"), str):
                    chunks.append(obj["delta"])
            parsed = "".join(chunks).strip()
        elif text:
            try:
                obj = json.loads(text)
                if isinstance(obj, dict):
                    msg = obj.get("message")
                    if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                        parsed = msg["content"].strip()
                    else:
                        for k in ("response", "content", "text"):
                            if isinstance(obj.get(k), str) and obj[k].strip():
                                parsed = obj[k].strip()
                                break
                else:
                    parsed = text
            except json.JSONDecodeError:
                parsed = text

        if not parsed:
            return fallback_text

        if parsed[-1] not in ".!?":
            last_punct = max(parsed.rfind("."), parsed.rfind("!"), parsed.rfind("?"))
            if last_punct != -1 and last_punct >= len(parsed) // 3:
                parsed = parsed[: last_punct + 1].strip()
            else:
                parsed = parsed + "."
        return parsed

    def _fallback_summary(self, rec: AlertRecord) -> str:
        return (
            f"{rec.event_type} 이벤트({rec.person_count}명, {rec.detail})가 감지되었습니다. "
            "비상통화 및 현장 안전 확인 조치를 즉시 진행하세요."
        )

    def _llm_worker_loop(self) -> None:
        while self._running.is_set():
            try:
                rec = self._llm_queue.get(timeout=0.3)
            except queue.Empty:
                continue
            if not self._running.is_set():
                break

            with self._state_lock:
                if self._llm_busy:
                    continue
                self._llm_busy = True

            t0 = time.perf_counter()
            fallback = self._fallback_summary(rec)
            try:
                payload = json.dumps(
                    {
                        "messages": [{"role": "user", "content": self._build_prompt(rec)}],
                        "max_tokens": self.max_tokens,
                        "stream": False,
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
                req = urllib.request.Request(
                    self.llm_url,
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.llm_timeout_sec) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                summary = self._parse_and_finalize_text(raw, fallback)
                status = "ok"
            except Exception:
                summary = fallback
                status = "fallback"
            finally:
                elapsed_sec = round(time.perf_counter() - t0, 2)
                with self._state_lock:
                    self._llm_busy = False

            report_item = {
                "event_id": rec.event_id,
                "timestamp": rec.timestamp,
                "event_type": rec.event_type,
                "detail": rec.detail,
                "person_count": rec.person_count,
                "snapshots": rec.snapshots,
                "summary": summary,
                "elapsed_sec": elapsed_sec,
                "llm_status": status,
            }
            self._append_jsonl(self.reports_path, report_item)
            if self.on_llm_report:
                try:
                    self.on_llm_report(report_item)
                except Exception:
                    pass

    def stop(self) -> None:
        self._running.clear()
        self._llm_thread.join(timeout=2.0)
