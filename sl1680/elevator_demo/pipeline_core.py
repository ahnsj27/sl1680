import collections
import json
import os
import queue
import threading
import time
import urllib.request
from dataclasses import dataclass, field

LLM_HOST = os.environ.get("ELEVATOR_LLM_HOST", "127.0.0.1")
LLM_PORT = int(os.environ.get("ELEVATOR_LLM_PORT", "8080"))
LLM_ENDPOINT = "/api/chat"
REPORTS_PATH = "./llm_reports.jsonl"


@dataclass
class EventAlert:
    event_type: str          # "FALL", "SCREAM", "FIGHT"
    detail: str              # 판별 근거 문자열
    person_count: int        # 현재 감지 인원 수
    snapshots: list[str]     # before / now / after 파일명
    timestamp: float = field(default_factory=time.time)


class HybridControlPipeline:
    """NPU 비전 + 오디오/STT + CPU 융합 판별 + 로컬 LLM 브리핑 코어"""

    def __init__(self, snapshot_dir: str = "./snapshots"):
        self.snapshot_dir = snapshot_dir
        os.makedirs(self.snapshot_dir, exist_ok=True)

        self.running = True
        self.lock = threading.Lock()

        # 최근 프레임 링버퍼 및 최신 추론 결과
        self.frame_ring: collections.deque[tuple[float, bytes]] = collections.deque(maxlen=30)
        self.latest_persons: list[dict] = []

        # 이벤트 홀드 타이머(초) 및 오디오/STT 단서
        self.fall_hold_until = 0.0
        self.scream_hold_until = 0.0
        self.fight_hold_until = 0.0
        self.loud_noise_hold_until = 0.0
        self.hostile_hold_until = 0.0
        self.hostile_keyword = ""

        # 스냅샷 및 LLM 호출 쿨다운 관리
        self.last_snapshot_at: dict[str, float] = {}
        self.last_llm_at: dict[str, float] = {}
        self.llm_busy = False
        self.latest_summary = "로컬 LLM 대기 중"

        # STT / LLM 비동기 큐
        self.stt_queue: queue.Queue = queue.Queue(maxsize=4)
        self.llm_queue: queue.Queue[EventAlert] = queue.Queue(maxsize=8)

    def start(self):
        threads = [
            threading.Thread(target=self._npu_worker, daemon=True),
            threading.Thread(target=self._audio_worker, daemon=True),
            threading.Thread(target=self._stt_worker, daemon=True),
            threading.Thread(target=self._llm_worker, daemon=True),
        ]
        for t in threads:
            t.start()

    def stop(self):
        self.running = False

    def _fuse_fight(self, persons: list[dict], now: float) -> tuple[bool, str]:
        """다중 인원 겹침 오탐 방지를 위해 오디오/STT 단서가 동반될 때만 다툼 판별"""
        if len(persons) < 2:
            return False, ""

        with self.lock:
            scream_on = now < self.scream_hold_until
            loud_on = now < self.loud_noise_hold_until
            hostile_kw = self.hostile_keyword if now < self.hostile_hold_until else ""

        if not (scream_on or loud_on or hostile_kw):
            return False, ""

        reasons = []
        if scream_on:
            reasons.append("고성/비명동반")
        elif loud_on:
            reasons.append("주변고성/충격음")
        if hostile_kw:
            reasons.append(f"욕설/폭언('{hostile_kw}')")

        return True, "+".join(reasons)

    def _emit_alert(self, event_type: str, detail: str, person_count: int):
        now = time.time()
        if now - self.last_snapshot_at.get(event_type, 0.0) < 4.0:
            return
        self.last_snapshot_at[event_type] = now

        ts_label = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
        saved = [
            f"{ts_label}_{event_type}_before.jpg",
            f"{ts_label}_{event_type}_now.jpg",
        ]

        def _capture_after_and_enqueue():
            time.sleep(0.7)
            if not self.running:
                return
            saved.append(f"{ts_label}_{event_type}_after.jpg")
            alert = EventAlert(
                event_type=event_type,
                detail=detail,
                person_count=person_count,
                snapshots=saved,
                timestamp=now,
            )
            if now - self.last_llm_at.get(event_type, 0.0) >= 15.0 and not self.llm_queue.full():
                self.last_llm_at[event_type] = now
                self.llm_queue.put_nowait(alert)

        threading.Thread(target=_capture_after_and_enqueue, daemon=True).start()

    def _npu_worker(self):
        while self.running:
            persons = self.latest_persons
            now = time.time()
            is_fight, fight_reason = self._fuse_fight(persons, now)
            if is_fight:
                with self.lock:
                    first_trigger = now >= self.fight_hold_until
                    self.fight_hold_until = now + 2.5
                if first_trigger:
                    self._emit_alert("FIGHT", fight_reason, len(persons))
            time.sleep(0.03)

    def _audio_worker(self):
        while self.running:
            time.sleep(0.08)

    def _stt_worker(self):
        while self.running:
            try:
                _audio_f32 = self.stt_queue.get(timeout=0.3)
            except queue.Empty:
                continue
            if not self.running:
                break

    def _llm_worker(self):
        while self.running:
            try:
                alert = self.llm_queue.get(timeout=0.3)
            except queue.Empty:
                continue
            if self.llm_busy:
                continue
            self.llm_busy = True
            try:
                summary = self._request_llm_summary(alert)
                with self.lock:
                    self.latest_summary = summary
                self._append_report_jsonl(alert, summary)
            finally:
                self.llm_busy = False

    def _request_llm_summary(self, alert: EventAlert) -> str:
        prompt = (
            f"이벤트: {alert.event_type}\n"
            f"상세근거: {alert.detail}\n"
            f"감지인원: {alert.person_count}명\n"
            f"스냅샷: {', '.join(alert.snapshots)}\n"
            "관제실용 핵심 상황 요약과 권장 조치 2~3문장으로 작성하세요."
        )
        payload = json.dumps(
            {
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 160,
                "stream": False,
            }
        ).encode("utf-8")

        url = f"http://{LLM_HOST}:{LLM_PORT}{LLM_ENDPOINT}"
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            if isinstance(body, dict):
                if "message" in body and isinstance(body["message"], dict):
                    return body["message"].get("content", "").strip()
                if "response" in body:
                    return str(body["response"]).strip()
            return "요약 응답 파싱 완료"
        except Exception as e:
            return f"로컬 LLM 요약 실패: {e}"

    def _append_report_jsonl(self, alert: EventAlert, summary: str):
        record = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(alert.timestamp)),
            "event_type": alert.event_type,
            "detail": alert.detail,
            "person_count": alert.person_count,
            "snapshots": alert.snapshots,
            "summary": summary,
        }
        with open(REPORTS_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
