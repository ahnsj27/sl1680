import argparse
import json
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    obj["_line"] = line_no
                    rows.append(obj)
            except json.JSONDecodeError:
                continue
    return rows


def _fallback_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(row.get("timestamp", "")).strip(),
        str(row.get("event_type", "")).strip().upper(),
        str(row.get("detail", "")).strip(),
    )


def merge_logs(events_path: Path, reports_path: Path) -> list[dict[str, Any]]:
    events = _load_jsonl(events_path)
    reports = _load_jsonl(reports_path)

    report_by_id: dict[str, dict[str, Any]] = {}
    report_by_fallback: dict[tuple[str, str, str], dict[str, Any]] = {}

    for rep in reports:
        eid = str(rep.get("event_id", "")).strip()
        if eid:
            report_by_id[eid] = rep
        else:
            report_by_fallback[_fallback_key(rep)] = rep

    merged: list[dict[str, Any]] = []
    matched_report_ids: set[str] = set()

    for ev in events:
        eid = str(ev.get("event_id", "")).strip()
        rep = report_by_id.get(eid) if eid else None
        if rep is None:
            rep = report_by_fallback.get(_fallback_key(ev))

        if rep is not None:
            rep_id = str(rep.get("event_id", "")).strip()
            if rep_id:
                matched_report_ids.add(rep_id)
            llm_state = str(rep.get("llm_status", "completed"))
            summary = rep.get("summary")
            elapsed_sec = rep.get("elapsed_sec")
            snaps = rep.get("snapshots") or ev.get("snapshots") or []
        else:
            llm_state = "pending_or_skipped"
            summary = None
            elapsed_sec = None
            snaps = ev.get("snapshots") or []

        merged.append(
            {
                "event_id": eid or f"(no-id@L{ev.get('_line')})",
                "timestamp": ev.get("timestamp", ""),
                "event_type": str(ev.get("event_type", "")).upper(),
                "person_count": ev.get("person_count", 0),
                "detail": ev.get("detail", ""),
                "snapshots": snaps,
                "llm_status": llm_state,
                "elapsed_sec": elapsed_sec,
                "summary": summary,
            }
        )

    for rep in reports:
        rep_id = str(rep.get("event_id", "")).strip()
        if rep_id and rep_id in matched_report_ids:
            continue
        if not rep_id and _fallback_key(rep) in {_fallback_key(m) for m in merged}:
            continue
        merged.append(
            {
                "event_id": rep_id or f"(report-only@L{rep.get('_line')})",
                "timestamp": rep.get("timestamp", ""),
                "event_type": str(rep.get("event_type", "")).upper(),
                "person_count": rep.get("person_count", 0),
                "detail": rep.get("detail", ""),
                "snapshots": rep.get("snapshots") or [],
                "llm_status": str(rep.get("llm_status", "report_only")),
                "elapsed_sec": rep.get("elapsed_sec"),
                "summary": rep.get("summary"),
            }
        )

    return merged


def print_table(rows: list[dict[str, Any]], only_missing: bool = False) -> None:
    filtered = [r for r in rows if not only_missing or r["summary"] in (None, "")]
    if not filtered:
        print("출력할 이벤트가 없습니다.")
        return

    print(f"총 {len(filtered)}건 (전체 매칭 대상 {len(rows)}건)\n")
    for idx, r in enumerate(filtered, start=1):
        elapsed = f"{r['elapsed_sec']}s" if r["elapsed_sec"] is not None else "-"
        snaps = ", ".join(r["snapshots"]) if r["snapshots"] else "-"
        summary_text = r["summary"] if r["summary"] else "[요약 미생성 / 대기 또는 쿨다운]"
        print(f"[{idx}] {r['timestamp']} | {r['event_type']} | id={r['event_id']}")
        print(f"    인원={r['person_count']}명 | 상태={r['llm_status']} | LLM={elapsed}")
        print(f"    근거: {r['detail']}")
        print(f"    스냅샷: {snaps}")
        print(f"    요약: {summary_text}")
        print("-" * 76)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="events.jsonl과 llm_reports.jsonl을 event_id 기준으로 병합 출력합니다."
    )
    parser.add_argument("--events", default="./events.jsonl", help="원본 이벤트 JSONL 경로")
    parser.add_argument("--reports", default="./llm_reports.jsonl", help="LLM 요약 JSONL 경로")
    parser.add_argument("--json", action="store_true", help="병합 결과를 JSON 배열로 출력")
    parser.add_argument(
        "--only-missing",
        action="store_true",
        help="요약(summary)이 아직 없는 이벤트만 필터링해 출력",
    )
    args = parser.parse_args()

    rows = merge_logs(Path(args.events), Path(args.reports))
    if args.json:
        filtered = [r for r in rows if not args.only_missing or r["summary"] in (None, "")]
        print(json.dumps(filtered, ensure_ascii=False, indent=2))
    else:
        print_table(rows, only_missing=args.only_missing)


if __name__ == "__main__":
    main()
