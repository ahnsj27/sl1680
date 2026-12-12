import json
import os
import threading
import time
import urllib.request
from dataclasses import dataclass, field

LLM_HOST = os.environ.get("ELEVATOR_LLM_HOST", "127.0.0.1")
LLM_PORT = int(os.environ.get("ELEVATOR_LLM_PORT", "8080"))
LLM_ENDPOINT = "/api/chat"
DEFAULT_REPORTS_PATH = "./llm_reports.jsonl"

EVENT_PROMPT_TEMPLATES: dict[str, str] = {
    "FALL": (
        "[이벤트: 쓰러짐(FALL)]\n"
        "시각: {timestamp} / 인원: {person_count}명\n"
        "판별근거: {detail}\n"
        "스냅샷: {snapshots_str}\n"
        "지시: 탑승자 쓰러짐 징후와 현재 감지 인원을 간결히 요약하고, "
        "비상통화 확인 및 현장·안전관리실 출동 조치를 2문장 이내로 작성하세요."
    ),
    "SCREAM": (
        "[이벤트: 비명/구조요청(SCREAM)]\n"
        "시각: {timestamp} / 인원: {person_count}명\n"
        "판별근거: {detail}\n"
        "스냅샷: {snapshots_str}\n"
        "지시: 비명 또는 구조요청 키워드·발화 단서를 중심으로 긴급도를 요약하고, "
        "즉시 비상통화 응답 및 현장 확인 조치를 2문장 이내로 작성하세요."
    ),
    "FIGHT": (
        "[이벤트: 다툼(FIGHT)]\n"
        "시각: {timestamp} / 인원: {person_count}명\n"
        "판별근거: {detail}\n"
        "스냅샷: {snapshots_str}\n"
        "지시: 시각적 근접·움직임과 함께 감지된 소음·충격음·욕설 단서를 요약하고, "
        "상황 모니터링 강화 및 관리실 개입 조치를 2문장 이내로 작성하세요."
    ),
}

DEFAULT_PROMPT_TEMPLATE = (
    "[이벤트: {event_type}]\n"
    "시각: {timestamp} / 인원: {person_count}명\n"
    "판별근거: {detail}\n"
    "스냅샷: {snapshots_str}\n"
    "지시: 감지된 이상 징후와 인원 수를 2문장 이내로 요약하고 권장 관제 조치를 제시하세요."
)


@dataclass
class AlertContext:
    event_type: str
    detail: str
    person_count: int
    snapshots: list[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


class EventLlmReporter:
    """이벤트별 로컬 LLM 요약 생성 및 llm_reports.jsonl 기록기"""

    def __init__(
        self,
        reports_path: str = DEFAULT_REPORTS_PATH,
        llm_host: str = LLM_HOST,
        llm_port: int = LLM_PORT,
        llm_endpoint: str = LLM_ENDPOINT,
        timeout_sec: float = 45.0,
        max_tokens: int = 160,
    ):
        self.reports_path = reports_path
        self.llm_url = f"http://{llm_host}:{llm_port}{llm_endpoint}"
        self.timeout_sec = timeout_sec
        self.max_tokens = max_tokens
        self._file_lock = threading.Lock()

    def build_prompt(self, ctx: AlertContext) -> str:
        ev = ctx.event_type.upper()
        ts_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ctx.timestamp))
        snap_str = ", ".join(ctx.snapshots) if ctx.snapshots else "없음"
        template = EVENT_PROMPT_TEMPLATES.get(ev, DEFAULT_PROMPT_TEMPLATE)
        return template.format(
            event_type=ev,
            timestamp=ts_str,
            person_count=int(ctx.person_count),
            detail=ctx.detail or "상세 없음",
            snapshots_str=snap_str,
        )

    def summarize_and_record(self, ctx: AlertContext) -> dict:
        prompt = self.build_prompt(ctx)
        payload = json.dumps(
            {
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": self.max_tokens,
                "stream": False,
            },
            ensure_ascii=False,
        ).encode("utf-8")

        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(
                self.llm_url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw_body = resp.read().decode("utf-8")
            elapsed_sec = round(time.perf_counter() - t0, 2)
            summary = self._extract_summary(raw_body)
        except Exception as exc:
            elapsed_sec = round(time.perf_counter() - t0, 2)
            summary = f"로컬 LLM 요약 실패: {exc}"

        return self.append_report(ctx, summary=summary, elapsed_sec=elapsed_sec)

    def append_report(self, ctx: AlertContext, summary: str, elapsed_sec: float) -> dict:
        ev = ctx.event_type.upper()
        ts_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ctx.timestamp))
        record = {
            "timestamp": ts_str,
            "event_type": ev,
            "detail": ctx.detail,
            "person_count": int(ctx.person_count),
            "snapshots": list(ctx.snapshots),
            "summary": summary.strip(),
            "elapsed_sec": round(float(elapsed_sec), 2),
        }

        parent_dir = os.path.dirname(os.path.abspath(self.reports_path))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._file_lock:
            with open(self.reports_path, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
        return record

    @staticmethod
    def _extract_summary(raw_body: str) -> str:
        text = raw_body.strip()
        if not text:
            return "빈 응답"

        # SSE 스트림(data: {"delta": "..."}) 형태가 반환된 경우 delta 조각을 이어 붙임
        if "data:" in text:
            deltas: list[str] = []
            for line in text.splitlines():
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if not payload_str or payload_str == "[DONE]":
                    continue
                try:
                    item = json.loads(payload_str)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict) and isinstance(item.get("delta"), str):
                    deltas.append(item["delta"])
            if deltas:
                return "".join(deltas).strip()

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return text

        if isinstance(data, dict):
            msg = data.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                return msg["content"].strip()
            for key in ("response", "content", "text"):
                val = data.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
        return "요약 응답 파싱 완료"


if __name__ == "__main__":
    reporter = EventLlmReporter(reports_path=DEFAULT_REPORTS_PATH)
    sample_ctx = AlertContext(
        event_type="FIGHT",
        detail="초근접(0.42)+주변고성/충격음+욕설/폭언('시발')",
        person_count=2,
        snapshots=[
            "20261212_132400_FIGHT_before.jpg",
            "20261212_132400_FIGHT_now.jpg",
            "20261212_132400_FIGHT_after.jpg",
        ],
    )
    saved_record = reporter.summarize_and_record(sample_ctx)
    print(json.dumps(saved_record, ensure_ascii=False, indent=2))
