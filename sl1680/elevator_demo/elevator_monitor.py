#!/usr/bin/env python3
"""
SL1680 엘리베이터 안전 모니터링 실시간 멀티모달 엣지 AI 데모
- NPU (SyNAP YOLOv8s-Pose): 인원 감지, 17개 인체 관절(키포인트) 추정, 쓰러짐(Fall) 및 다툼(Fight) 판별
- USB Audio (ALSA / XMOS XVF3800): 실시간 음압(RMS) 급상승 및 고주파 에너지 비율 분석을 통한 비명(Scream) 감지
- 이상 징후 발생 시 즉각적인 시각 경보 + 비명/위험 시점 전후 스냅샷 자동 저장
"""

import collections
import ctypes
import faulthandler
import glob
import http.client
import io
import json
import math
import os
import queue
import re
import signal
import struct
import subprocess
import threading
import time
import tkinter as tk
from tkinter import scrolledtext
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

import sys
STT_DIR = "/home/debian/nfs/stt"
if STT_DIR not in sys.path:
    sys.path.insert(0, STT_DIR)

try:
    from audio_vad import AlsaVadStreamer
except Exception:
    AlsaVadStreamer = None

try:
    from sensevoice_stt import SenseVoiceSTT
except Exception:
    SenseVoiceSTT = None

try:
    from enc_media_codec import EncryptedMediaVault
except Exception:
    EncryptedMediaVault = None


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(SCRIPT_DIR, "config.json")
SNAPSHOT_DIR = os.path.join(SCRIPT_DIR, "snapshots")
LLM_REPORTS_PATH = os.path.join(SCRIPT_DIR, "llm_reports.jsonl")
LLM_HOST = os.environ.get("ELEVATOR_LLM_HOST", "127.0.0.1")
LLM_PORT = int(os.environ.get("ELEVATOR_LLM_PORT", "8080"))
LLM_ENDPOINT = "/api/chat"
TMP_FRAME_PATH = "/dev/shm/sl1680_elev_frame.jpg"

POSE_MODEL_PATH = "/usr/share/synap/models/object_detection/body_pose/model/yolov8s-pose/model.synap"

WIDTH = 640
HEIGHT = 480
FPS = 30
FRAME_BYTES = WIDTH * HEIGHT * 3

POSE_CONF_THRESH = 0.35
KP_VIS_THRESH = 0.35

DEFAULT_THRESHOLDS = {
    "fall_aspect": 1.18,      # 바운딩 박스 가로/세로 비율
    "fall_angle": 52.0,       # 상체(어깨-골반) 기울기(도)
    "scream_mult": 4.5,       # 배경 소음 대비 음압 배수
    "scream_hf": 0.38,        # 1.2~4.5kHz 고주파 에너지 비율
    "fight_dist": 0.55,       # 인원 간 정규화 중심 거리
    "fight_score": 2.0,       # 다툼 복합 판별 점수 기준
    "loud_mult": 2.8,         # 주변 고성/충격음 배경 소음 대비 배수
    "loud_rms_min": 900.0,    # 주변 고성/충격음 최소 RMS 기준
}


class AlsaAlertBeeper:
    """libasound.so.2 직접 호출을 통한 비차단(Non-blocking) 경보음 출력기"""

    def __init__(self, playback_device: str = "plughw:2,0"):
        self.playback_device = playback_device
        self.lib = None
        self.lock = threading.Lock()
        self.last_beep_at = 0.0
        try:
            lib = ctypes.CDLL("libasound.so.2")
            lib.snd_pcm_open.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
            lib.snd_pcm_open.restype = ctypes.c_int
            lib.snd_pcm_set_params.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_int, ctypes.c_uint
            ]
            lib.snd_pcm_set_params.restype = ctypes.c_int
            lib.snd_pcm_writei.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            lib.snd_pcm_writei.restype = ctypes.c_long
            lib.snd_pcm_drop.argtypes = [ctypes.c_void_p]
            lib.snd_pcm_close.argtypes = [ctypes.c_void_p]
            self.lib = lib
        except Exception:
            self.lib = None

    def _tone_pcm(self, freq_hz: float, dur_sec: float, amp: float = 18000.0, sr: int = 48000, channels: int = 2) -> bytes:
        n = int(sr * dur_sec)
        fade = max(1, int(sr * 0.015))
        samples = []
        for i in range(n):
            env = 1.0
            if i < fade:
                env = i / fade
            elif i > n - fade:
                env = (n - i) / fade
            val = int(amp * env * math.sin(2.0 * math.pi * freq_hz * i / sr)) if freq_hz > 0 else 0
            val = max(-32767, min(32767, val))
            if channels == 2:
                samples.extend((val, val))
            else:
                samples.append(val)
        return struct.pack("<" + "h" * len(samples), *samples)

    def play_alarm(self, event_type: str, enabled: bool = True, cooldown: float = 2.0):
        if not enabled or self.lib is None:
            return
        now = time.time()
        if (now - self.last_beep_at) < cooldown:
            return
        self.last_beep_at = now

        patterns = {
            "FALL": [(880.0, 0.14), (0.0, 0.06), (660.0, 0.18), (0.0, 0.06), (880.0, 0.20)],
            "SCREAM": [(1320.0, 0.10), (0.0, 0.04), (1760.0, 0.10), (0.0, 0.04), (1320.0, 0.10), (0.0, 0.04), (1760.0, 0.14)],
            "FIGHT": [(1046.5, 0.12), (0.0, 0.05), (1046.5, 0.12), (0.0, 0.05), (1396.9, 0.22)],
            "TEST": [(987.8, 0.12), (0.0, 0.05), (1318.5, 0.18)],
        }
        seq = patterns.get(event_type, patterns["TEST"])

        def _worker():
            if not self.lock.acquire(blocking=False):
                return
            try:
                sr = 48000
                channels = 2
                for dev in (self.playback_device.encode(), b"plughw:2,0", b"plughw:1,0", b"default", b"plughw:0,0"):
                    pcm = ctypes.c_void_p()
                    # SND_PCM_PLAYBACK=0, SND_PCM_BLOCKING=0 (완전 재생 보장)
                    if self.lib.snd_pcm_open(ctypes.byref(pcm), dev, 0, 0) != 0:
                        continue
                    try:
                        # format=2 (S16_LE), access=3 (RW_INTERLEAVED), channels=2, rate=48000
                        if self.lib.snd_pcm_set_params(pcm, 2, 3, channels, sr, 1, 300000) == 0:
                            for freq, dur in seq:
                                frames = int(sr * dur)
                                buf = self._tone_pcm(freq, dur, amp=0.0 if freq <= 0 else 18000.0, sr=sr, channels=channels)
                                self.lib.snd_pcm_writei(pcm, buf, frames)
                            self.lib.snd_pcm_drain(pcm)
                            break
                    finally:
                        self.lib.snd_pcm_close(pcm)
            finally:
                self.lock.release()

        threading.Thread(target=_worker, daemon=True).start()

# COCO 17 Keypoints 스켈레톤 연결선
SKELETON_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),          # 머리/얼굴
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), # 어깨/팔
    (5, 11), (6, 12), (11, 12),              # 몸통
    (11, 13), (13, 15), (12, 14), (14, 16),  # 다리
]


def find_usb_camera() -> str:
    for vdir in sorted(glob.glob("/sys/class/video4linux/video*")):
        try:
            with open(os.path.join(vdir, "index"), "r", encoding="utf-8") as f:
                if f.read().strip() != "0":
                    continue
            dev_link = os.path.realpath(os.path.join(vdir, "device"))
            with open(os.path.join(vdir, "name"), "r", encoding="utf-8") as f:
                name = f.read().strip()
            if "usb" in dev_link.lower() or "usb" in name.lower() or "camera" in name.lower():
                return f"/dev/{os.path.basename(vdir)}"
        except OSError:
            continue
    return "/dev/video4"


def list_alsa_devices(stream_type: str = "capture") -> list[tuple[str, str]]:
    """ALSA 시스템에서 사용 가능한 녹음(capture) 또는 재생(playback) 장치 목록을 (plughw:X,Y, 표시명) 튜플 리스트로 반환"""
    flag = "-l"
    cmd = ["arecord", flag] if stream_type == "capture" else ["aplay", flag]
    devices: list[tuple[str, str]] = []
    if stream_type == "capture":
        devices.append(("auto", "자동 감지 (XVF3800 우선)"))
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                m = re.match(r"^card\s+(\d+):\s+([^\[]+)\[([^\]]+)\],\s+device\s+(\d+):\s+([^\[]+)", line.strip())
                if m:
                    c_idx, c_short, c_long, d_idx, d_name = m.groups()
                    dev_id = f"plughw:{c_idx},{d_idx}"
                    label = f"{dev_id} ({c_long.strip()} - {d_name.strip()})"
                    devices.append((dev_id, label))
    except Exception:
        pass
    if not any(d[0] == "plughw:2,0" for d in devices):
        devices.append(("plughw:2,0", "plughw:2,0 (XVF3800 Voice Processor)"))
    if stream_type == "playback" and not any(d[0] == "plughw:1,0" for d in devices):
        devices.append(("plughw:1,0", "plughw:1,0 (dolphin-asoc)"))
    return devices


def run_synap_pose(image_path: str, score_thresh: float = POSE_CONF_THRESH) -> list[dict]:
    res = subprocess.run(
        [
            "synap_cli_od",
            "-m", POSE_MODEL_PATH,
            "--score-threshold", str(score_thresh),
            image_path,
        ],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if res.returncode != 0:
        return []
    idx = res.stdout.find("{")
    if idx == -1:
        return []
    return json.loads(res.stdout[idx:]).get("items", [])


def bbox_iou(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix1 = max(x1, x2)
    iy1 = max(y1, y2)
    ix2 = min(x1 + w1, x2 + w2)
    iy2 = min(y1 + h1, y2 + h2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0.0


def analyze_pose_person(item: dict, fall_aspect: float = 1.18, fall_angle: float = 52.0) -> dict:
    """개별 인원의 바운딩 박스 및 17개 키포인트로 쓰러짐(Fall) 및 공격 자세 분석"""
    bb = item.get("bounding_box", {})
    org = bb.get("origin", {})
    sz = bb.get("size", {})
    x, y, w, h = float(org.get("x", 0)), float(org.get("y", 0)), float(sz.get("x", 0)), float(sz.get("y", 0))
    pts = item.get("landmarks", {}).get("points", [])

    aspect = w / max(h, 1.0)
    fall_reasons = []

    # 1) 바운딩 박스 종횡비 (가로가 세로보다 넓고 하단 위치)
    if aspect >= fall_aspect and (y + h) > HEIGHT * 0.45:
        fall_reasons.append(f"가로비율({aspect:.2f})")

    # 2) 상체 기울기 및 머리-엉덩이 높이 차 (COCO: 0=코, 5=좌어깨, 6=우어깨, 11=좌골반, 12=우골반, 15/16=발목)
    def valid_pt(idx: int):
        if idx < len(pts) and pts[idx].get("visibility", 0.0) >= KP_VIS_THRESH:
            return float(pts[idx]["x"]), float(pts[idx]["y"])
        return None

    shoulders = [p for p in (valid_pt(5), valid_pt(6)) if p is not None]
    hips = [p for p in (valid_pt(11), valid_pt(12)) if p is not None]
    ankles = [p for p in (valid_pt(15), valid_pt(16)) if p is not None]
    nose = valid_pt(0)

    torso_angle_deg = 0.0
    if shoulders and hips:
        sx = sum(p[0] for p in shoulders) / len(shoulders)
        sy = sum(p[1] for p in shoulders) / len(shoulders)
        hx = sum(p[0] for p in hips) / len(hips)
        hy = sum(p[1] for p in hips) / len(hips)
        dx = abs(sx - hx)
        dy = abs(sy - hy)
        torso_angle_deg = math.degrees(math.atan2(dx, max(dy, 1e-3)))
        if torso_angle_deg >= fall_angle:
            fall_reasons.append(f"상체기울기({torso_angle_deg:.0f}°)")

    if nose and ankles:
        ay = sum(p[1] for p in ankles) / len(ankles)
        if abs(nose[1] - ay) < HEIGHT * 0.18:
            fall_reasons.append("머리-발목수평")

    # 팔 휘두름/올림 (다툼 보조 지표: 손목(9,10)이 어깨(5,6)보다 높거나 바깥으로 크게 뻗음)
    raised_hands = False
    wrists = [p for p in (valid_pt(9), valid_pt(10)) if p is not None]
    if shoulders and wrists:
        min_sy = min(p[1] for p in shoulders)
        if any(wy < min_sy - 10.0 for _, wy in wrists):
            raised_hands = True

    is_fall = len(fall_reasons) >= 1 and (aspect >= (fall_aspect * 0.88) or torso_angle_deg >= fall_angle)
    return {
        "bbox": (x, y, w, h),
        "conf": float(item.get("confidence", 0.0)),
        "points": pts,
        "center": (x + w * 0.5, y + h * 0.5),
        "diag": math.hypot(w, h),
        "is_fall": is_fall,
        "fall_reason": ",".join(fall_reasons),
        "raised_hands": raised_hands,
    }


def analyze_fight(
    persons: list[dict],
    prev_centers: list[tuple[float, float]],
    scream_active: bool,
    loud_noise_active: bool = False,
    hostile_keyword: str = "",
    fight_dist: float = 0.55,
    fight_score: float = 2.0,
) -> tuple[bool, str]:
    """
    2인 이상 근접 + 반드시 오디오 단서(고성/비명, 주변 충격음/고함, 욕설/폭언)가 동반될 때만 다툼으로 판별.
    혼잡한 엘리베이터에서 여러 명이 단순히 겹쳐 서 있거나 지나가는 시각적 중첩(IoU/근접)만으로는 절대 경보를 울리지 않음.
    """
    if len(persons) < 2:
        return False, ""

    # 오디오 단서(비명/고성, 주변 고성·충격음, 욕설/폭언) 중 최소 1개 이상이 활성 상태여야만 다툼 후보로 인정
    has_audio_cue = bool(scream_active or loud_noise_active or hostile_keyword)
    if not has_audio_cue:
        return False, ""

    best_score = 0.0
    best_reason = ""
    for i in range(len(persons)):
        for j in range(i + 1, len(persons)):
            p1, p2 = persons[i], persons[j]
            iou = bbox_iou(p1["bbox"], p2["bbox"])
            dist = math.hypot(p1["center"][0] - p2["center"][0], p1["center"][1] - p2["center"][1])
            avg_diag = max((p1["diag"] + p2["diag"]) * 0.5, 1.0)
            norm_dist = dist / avg_diag

            # 근접도 점수 (중심이 박스 대각선의 fight_dist 배 이내로 밀착, 또는 욕설/폭언 동반 시 약간 넓은 거리도 허용)
            effective_dist = fight_dist * (1.25 if hostile_keyword else 1.0)
            close_contact = norm_dist < effective_dist or iou > 0.12
            if not close_contact:
                continue

            score = 0.0
            reasons = []
            if iou > 0.15:
                score += 1.0
                reasons.append(f"신체접촉(IoU={iou:.2f})")
            elif norm_dist < effective_dist:
                score += 0.8
                reasons.append(f"초근접({norm_dist:.2f})")

            if p1["raised_hands"] or p2["raised_hands"]:
                score += 0.8
                reasons.append("팔휘두름")

            if scream_active:
                score += 1.5
                reasons.append("고성/비명동반")
            elif loud_noise_active:
                score += 1.2
                reasons.append("주변고성/충격음")

            if hostile_keyword:
                score += 1.5
                reasons.append(f"욕설/폭언('{hostile_keyword}')")

            # 이전 프레임 대비 급격한 중심 이동량
            if prev_centers:
                motion = 0.0
                for p in (p1, p2):
                    d_min = min(math.hypot(p["center"][0] - pc[0], p["center"][1] - pc[1]) for pc in prev_centers)
                    motion = max(motion, d_min / max(p["diag"], 1.0))
                if motion > 0.12:
                    score += 0.8
                    reasons.append(f"격렬움직임({motion:.2f})")

            if score > best_score:
                best_score = score
                best_reason = "+".join(reasons)

    return (best_score >= fight_score), best_reason


def analyze_scream_chunk(
    chunk: np.ndarray,
    baseline_rms: float,
    scream_mult: float = 4.5,
    scream_hf: float = 0.38,
) -> tuple[bool, float, float, float]:
    """
    16kHz PCM 오디오 청크에서 비명(Scream) 판별:
    1) 음압(AC RMS) 급상승 (배경 소음 대비 scream_mult 배 이상 & 절대 기준 초과)
    2) 고주파 에너지 비율 (1.2kHz ~ 4.5kHz 대역 에너지 비중 >= scream_hf, 일반 저음 쿵 소리 배제)
    """
    x = chunk.astype(np.float32)
    x = x - float(np.mean(x))
    rms = float(np.sqrt(np.mean(x ** 2)))
    if rms < 1.0:
        return False, 0.0, 0.0, 0.0

    # FFT 스펙트럼 분석 (sr=16000Hz)
    win = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * win)) ** 2
    freqs = np.fft.rfftfreq(len(x), d=1.0 / 16000.0)
    total_energy = float(np.sum(spec)) + 1e-9
    scream_band = (freqs >= 1200.0) & (freqs <= 4500.0)
    high_ratio = float(np.sum(spec[scream_band])) / total_energy

    # 피크 주파수
    peak_freq = float(freqs[int(np.argmax(spec))])

    rms_gate = max(baseline_rms * scream_mult, 2200.0)
    is_scream = (rms >= rms_gate) and (high_ratio >= scream_hf) and (peak_freq >= 700.0)
    return is_scream, rms, high_ratio, peak_freq


DISTRESS_KEYWORDS = [
    # 1) 직접 구조 요청 (한국어)
    "사람살려",
    "살려줘",
    "살려주",
    "살려주세요",
    "도와줘",
    "도와주",
    "도와주세요",
    "도움요청",
    "도움이필요",
    "구해줘",
    "구해주",
    "구조해",
    "구조요청",
    "누구없어요",
    "거기누구",
    "밖에누구",
    # 2) 신고 및 응급 의료 상황
    "신고해",
    "경찰불러",
    "구급차",
    "119",
    "112",
    "응급",
    "위급",
    "위험해",
    "쓰러졌",
    "기절했",
    "의식이없",
    "숨을못",
    "호흡곤란",
    "가슴이아파",
    "피나",
    "피가나",
    "다쳤어",
    # 3) 폭행·위협·제지 표현
    "하지마",
    "그만해",
    "때리지마",
    "밀지마",
    "놓아줘",
    "놔줘",
    "오지마",
    "다가오지마",
    "위협",
    "폭행",
    "강도",
    "괴한",
    "무서워",
    # 4) 엘리베이터 갇힘·고장·화재
    "갇혔",
    "갇혀",
    "문열어",
    "문이안열",
    "엘리베이터고장",
    "멈췄어",
    "추락",
    "비상벨",
    "인터폰",
    "불이야",
    "연기나",
    "타는냄새",
    # 5) 감탄사/비명 발화 (오탐 방지를 위해 정확 일치 또는 2음절 이상)
    "으악",
    "꺄악",
    "아악",
    # 6) 영어 구조·응급 요청 (SenseVoice 다국어 오인식/영문 발화 대응)
    "헬프미",
    "헬미",
    "help",
    "help me",
    "somebody help",
    "save me",
    "emergency",
    "call 911",
    "call 119",
    "call the police",
    "let me out",
    "i am trapped",
    "im trapped",
    "stop it",
    "dont touch me",
    "fire",
]


def match_distress_keyword(text: str) -> str | None:
    """인식된 한국어/영어 발화에서 구조 요청 및 위급 키워드를 탐지"""
    raw_lower = text.strip().lower()
    cleaned = re.sub(r"[^\w가-힣a-zA-Z0-9]", "", raw_lower)
    if not cleaned:
        return None
    for kw in DISTRESS_KEYWORDS:
        # 순수 영문/숫자 짧은 키워드('help', 'fire', '119' 등)는 단어 경계 또는 문장 일치 우선 검사
        if re.fullmatch(r"[a-z0-9 ]+", kw):
            if re.search(rf"\b{re.escape(kw)}\b", raw_lower):
                return kw
        kw_norm = re.sub(r"[^\w가-힣a-zA-Z0-9]", "", kw).lower()
        if kw_norm and kw_norm in cleaned:
            return kw
    return None


HOSTILE_KEYWORDS = [
    # 한국어 욕설·폭언·시비·위협 표현
    "씨발",
    "시발",
    "개새끼",
    "새끼야",
    "이새끼",
    "병신",
    "미친놈",
    "미친년",
    "미쳤어",
    "미쳤냐",
    "지랄",
    "존나",
    "좆",
    "닥쳐",
    "꺼져",
    "죽을래",
    "죽여버",
    "죽인다",
    "패버려",
    "처맞을",
    "맞을래",
    "때려",
    "치지마",
    "밀지마",
    "놓으라고",
    "놔라",
    "왜때려",
    "싸우지마",
    "건드리지마",
    "시비",
    "협박",
    # 영어 욕설·폭언 표현
    "fuck",
    "fucking",
    "shit",
    "bitch",
    "asshole",
    "bastard",
    "shut up",
    "kill you",
]


def match_hostile_keyword(text: str) -> str | None:
    """인식된 발화에서 다툼·폭행과 연관된 욕설·폭언·시비 표현을 탐지"""
    raw_lower = text.strip().lower()
    cleaned = re.sub(r"[^\w가-힣a-zA-Z0-9]", "", raw_lower)
    if not cleaned:
        return None
    for kw in HOSTILE_KEYWORDS:
        if re.fullmatch(r"[a-z0-9 ]+", kw):
            if re.search(rf"\b{re.escape(kw)}\b", raw_lower):
                return kw
        kw_norm = re.sub(r"[^\w가-힣a-zA-Z0-9]", "", kw).lower()
        if kw_norm and kw_norm in cleaned:
            return kw
    return None


class ElevatorSafetyMonitor:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("SL1680 엘리베이터 안전 모니터링 AI (쓰러짐 / 비명 / 다툼 감지)")
        scr_w = self.root.winfo_screenwidth()
        scr_h = self.root.winfo_screenheight()
        # 1280x720 환경에서 상단 패널/타이틀바를 제외한 가용 영역 내에 창 전체(하단 버튼 포함)가 들어오도록 자동 조정
        win_w = min(1240, max(960, scr_w - 24))
        win_h = min(650, max(540, scr_h - 68))
        pos_x = max(0, (scr_w - win_w) // 2)
        pos_y = max(0, min(24, (scr_h - win_h) // 2))
        self.root.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        self.root.minsize(840, 500)
        self.root.protocol("WM_DELETE_WINDOW", self.quit_app)
        self.root.bind("<Escape>", lambda _e: self.quit_app())

        self.running = True
        self.ai_enabled = True
        self.sound_enabled = True
        self.save_mode = "event"  # "event" (이벤트 저장) | "always" (항상 저장)
        self.audio_capture_device = None
        self.audio_playback_device = "plughw:2,0"
        self.audio_restart_event = threading.Event()
        self.beeper = AlsaAlertBeeper(self.audio_playback_device)
        self.thresholds = dict(DEFAULT_THRESHOLDS)
        self._save_timer = None
        self.config_loaded = self._load_config()
        self.device = find_usb_camera()

        self.latest_frame = None
        self.ai_input_frame = None
        self.frame_ring = collections.deque(maxlen=30)  # 최근 약 1~1.5초 프레임 링버퍼 (전후 스냅샷용)
        self.latest_persons = []
        self.prev_centers = []
        self.last_npu_ms = 0.0
        self.view_w = WIDTH
        self.view_h = HEIGHT

        # 상태 플래그 및 유지 타이머
        self.fall_hold_until = 0.0
        self.fight_hold_until = 0.0
        self.scream_hold_until = 0.0
        self.loud_noise_hold_until = 0.0
        self.hostile_hold_until = 0.0
        self.hostile_keyword = ""
        self.fall_detail = ""
        self.fight_detail = ""
        self.scream_detail = ""
        self.last_snapshot_time = {}
        self.last_llm_time = {}
        self.llm_busy = False
        self.recent_logs = collections.deque(maxlen=25)
        self.llm_summary_text = "로컬 LLM 대기 중 (경보 발생 시 자동 요약)"

        # 오디오 상태
        self.audio_status = "초기화 중..."
        self.stt_status = "SenseVoice 로딩 대기"
        self.last_stt_text = ""
        self.stt_queue: queue.Queue = queue.Queue(maxsize=3)
        self.current_rms = 0.0
        self.baseline_rms = 450.0
        self.high_freq_ratio = 0.0

        self.frame_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self._ui_log_queue: queue.Queue = queue.Queue(maxsize=200)
        self._ui_llm_queue: queue.Queue = queue.Queue(maxsize=20)
        self.font = ImageFont.load_default()
        self.photo = None
        try:
            self.media_vault = EncryptedMediaVault() if EncryptedMediaVault is not None else None
        except Exception:
            self.media_vault = None

        self._build_ui()
        self._start_pipelines()

    def _load_config(self) -> bool:
        if not os.path.exists(CONFIG_PATH):
            return False
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data.get("sound_enabled"), bool):
                self.sound_enabled = data["sound_enabled"]
            if data.get("save_mode") in ("event", "always"):
                self.save_mode = data["save_mode"]
            if isinstance(data.get("audio_capture_device"), str) and data["audio_capture_device"]:
                self.audio_capture_device = data["audio_capture_device"]
            if isinstance(data.get("audio_playback_device"), str) and data["audio_playback_device"]:
                self.audio_playback_device = data["audio_playback_device"]
                self.beeper.playback_device = self.audio_playback_device
            saved_th = data.get("thresholds", {})
            if isinstance(saved_th, dict):
                for k, default_v in DEFAULT_THRESHOLDS.items():
                    if k in saved_th and isinstance(saved_th[k], (int, float)):
                        self.thresholds[k] = float(saved_th[k])
            return True
        except Exception:
            return False

    def _save_config(self):
        self._save_timer = None
        try:
            with self.state_lock:
                payload = {
                    "sound_enabled": bool(self.sound_enabled),
                    "save_mode": self.save_mode,
                    "audio_capture_device": self.audio_capture_device,
                "audio_playback_device": self.audio_playback_device,
                    "thresholds": {k: round(float(v), 4) for k, v in self.thresholds.items()},
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
            tmp_path = CONFIG_PATH + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, CONFIG_PATH)
        except Exception as e:
            self._append_log(f"[설정] 저장 오류: {e}")

    def _schedule_save_config(self, delay_ms: int = 350):
        if self._save_timer is not None:
            try:
                self.root.after_cancel(self._save_timer)
            except Exception:
                pass
        self._save_timer = self.root.after(delay_ms, self._save_config)

    def _build_ui(self):
        # 상단 경보 배너
        self.banner_var = tk.StringVar(value="정상 모니터링 중 (NORMAL)")
        self.banner_label = tk.Label(
            self.root,
            textvariable=self.banner_var,
            bg="#1f6feb",
            fg="white",
            font=("Sans", 13, "bold"),
            pady=5,
        )
        self.banner_label.pack(fill=tk.X)

        main_frame = tk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 좌측: 하단 컨트롤 바를 먼저 고정 배치해 1280x720에서도 버튼이 절대 가려지지 않도록 구성
        left_panel = tk.Frame(main_frame, bg="#111111")
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        ctrl_bar = tk.Frame(left_panel, bg="#1e1e1e", pady=5, padx=8)
        ctrl_bar.pack(side=tk.BOTTOM, fill=tk.X, padx=8, pady=(0, 6))

        self.video_canvas = tk.Canvas(left_panel, bg="black", highlightthickness=0)
        self.video_canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=(6, 4))
        self.video_canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas_img_id = None

        self.ai_btn = tk.Button(
            ctrl_bar,
            text="AI 감지: ON",
            command=self.toggle_ai,
            bg="#2ea043",
            fg="white",
            font=("Sans", 10, "bold"),
            padx=12,
        )
        self.ai_btn.pack(side=tk.LEFT)

        self.snap_btn = tk.Button(
            ctrl_bar,
            text="수동 스냅샷",
            command=lambda: self._capture_event_snapshots("MANUAL", "수동 캡처"),
            bg="#444c56",
            fg="white",
            font=("Sans", 10),
            padx=10,
        )
        self.snap_btn.pack(side=tk.LEFT, padx=6)

        self.sound_btn = tk.Button(
            ctrl_bar,
            text="경고음: ON" if self.sound_enabled else "경고음: OFF",
            command=self.toggle_sound,
            bg="#1f6feb" if self.sound_enabled else "#6e7781",
            fg="white",
            font=("Sans", 10, "bold"),
            padx=10,
        )
        self.sound_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.beep_test_btn = tk.Button(
            ctrl_bar,
            text="경고음 테스트",
            command=self.test_alarm_sound,
            bg="#444c56",
            fg="white",
            font=("Sans", 10),
            padx=10,
        )
        self.beep_test_btn.pack(side=tk.LEFT)

        self.save_mode_btn = tk.Button(
            ctrl_bar,
            text="저장: 항상" if self.save_mode == "always" else "저장: 이벤트",
            command=self.toggle_save_mode,
            bg="#9a6700" if self.save_mode == "always" else "#444c56",
            fg="white",
            font=("Sans", 10, "bold"),
            padx=10,
        )
        self.save_mode_btn.pack(side=tk.LEFT, padx=(6, 0))

        self.quit_btn = tk.Button(
            ctrl_bar,
            text="종료 (ESC)",
            command=self.quit_app,
            bg="#cf222e",
            fg="white",
            font=("Sans", 10, "bold"),
            padx=12,
        )
        self.quit_btn.pack(side=tk.RIGHT)

        # 좌측 하단: Record(마이크) / Play(스피커) 오디오 디바이스 선택 메뉴
        audio_sel_bar = tk.Frame(left_panel, bg="#181a1f", pady=4, padx=8)
        audio_sel_bar.pack(side=tk.BOTTOM, fill=tk.X, padx=8, pady=(0, 4))

        self.capture_devices = list_alsa_devices("capture")
        self.playback_devices = list_alsa_devices("playback")

        cap_init_id = self.audio_capture_device if self.audio_capture_device else "auto"
        if not any(d[0] == cap_init_id for d in self.capture_devices):
            self.capture_devices.append((cap_init_id, f"{cap_init_id} (사용자 지정)"))
        cap_init_label = next(lbl for did, lbl in self.capture_devices if did == cap_init_id)

        play_init_id = self.audio_playback_device or "plughw:2,0"
        if not any(d[0] == play_init_id for d in self.playback_devices):
            self.playback_devices.append((play_init_id, f"{play_init_id} (사용자 지정)"))
        play_init_label = next(lbl for did, lbl in self.playback_devices if did == play_init_id)

        tk.Label(audio_sel_bar, text="Record:", font=("Sans", 9, "bold"), bg="#181a1f", fg="#8b949e").pack(side=tk.LEFT)
        self.cap_dev_var = tk.StringVar(value=cap_init_label)
        self.cap_menu = tk.OptionMenu(
            audio_sel_bar,
            self.cap_dev_var,
            *[lbl for _, lbl in self.capture_devices],
            command=self._on_capture_device_change,
        )
        self.cap_menu.configure(
            font=("Sans", 8),
            bg="#2d333b",
            fg="white",
            activebackground="#444c56",
            activeforeground="white",
            highlightthickness=0,
            bd=1,
            width=26,
            anchor="w",
        )
        self.cap_menu["menu"].configure(font=("Sans", 8), bg="#2d333b", fg="white")
        self.cap_menu.pack(side=tk.LEFT, padx=(4, 10))

        tk.Label(audio_sel_bar, text="Play:", font=("Sans", 9, "bold"), bg="#181a1f", fg="#8b949e").pack(side=tk.LEFT)
        self.play_dev_var = tk.StringVar(value=play_init_label)
        self.play_menu = tk.OptionMenu(
            audio_sel_bar,
            self.play_dev_var,
            *[lbl for _, lbl in self.playback_devices],
            command=self._on_playback_device_change,
        )
        self.play_menu.configure(
            font=("Sans", 8),
            bg="#2d333b",
            fg="white",
            activebackground="#444c56",
            activeforeground="white",
            highlightthickness=0,
            bd=1,
            width=26,
            anchor="w",
        )
        self.play_menu["menu"].configure(font=("Sans", 8), bg="#2d333b", fg="white")
        self.play_menu.pack(side=tk.LEFT, padx=(4, 6))

        self.refresh_audio_btn = tk.Button(
            audio_sel_bar,
            text="새로고침",
            command=self._refresh_audio_menus,
            bg="#30363d",
            fg="#c9d1d9",
            font=("Sans", 8),
            padx=6,
            pady=1,
        )
        self.refresh_audio_btn.pack(side=tk.RIGHT)

        # 우측: 3대 이상징후 상태 카드 + 민감도 조절 + 이벤트 로그
        right_panel = tk.Frame(main_frame, width=380, bg="#f6f8fa", padx=10, pady=5)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y)
        right_panel.pack_propagate(False)

        tk.Label(right_panel, text="엘리베이터 이상 징후 판별", font=("Sans", 10, "bold"), bg="#f6f8fa").pack(anchor="w")

        self.card_fall = self._make_status_card(right_panel, "1. 쓰러짐 (Fall - Pose)", "정상")
        self.card_scream = self._make_status_card(right_panel, "2. 비명 / 구조요청 (Audio+STT)", "정상")
        self.card_fight = self._make_status_card(right_panel, "3. 다툼 (Fight - Pose+Audio)", "정상")

        self.info_label = tk.Label(
            right_panel,
            text="카메라/마이크 준비 중...",
            justify=tk.LEFT,
            bg="#ffffff",
            relief=tk.GROOVE,
            padx=8,
            pady=4,
            font=("Sans", 8),
        )
        self.info_label.pack(fill=tk.X, pady=(3, 3))

        self._build_tuning_panel(right_panel)

        llm_box = tk.LabelFrame(
            right_panel,
            text="로컬 LLM 실시간 상황 브리핑 (Qwen2.5)",
            font=("Sans", 9, "bold"),
            bg="#f6f8fa",
            fg="#0969da",
            padx=6,
            pady=3,
        )
        llm_box.pack(fill=tk.X, pady=(0, 4))

        llm_hdr = tk.Frame(llm_box, bg="#f6f8fa")
        llm_hdr.pack(fill=tk.X, pady=(0, 3))

        tk.Label(
            llm_hdr,
            text="관제 상황 자동 요약",
            font=("Sans", 8, "bold"),
            bg="#f6f8fa",
            fg="#57606a",
        ).pack(side=tk.LEFT)

        self.llm_test_btn = tk.Button(
            llm_hdr,
            text="LLM 요약 테스트",
            command=self.test_llm_summary,
            bg="#0969da",
            fg="white",
            font=("Sans", 8, "bold"),
            padx=8,
            pady=1,
            relief=tk.FLAT,
            cursor="hand2",
        )
        self.llm_test_btn.pack(side=tk.RIGHT)

        self.llm_summary_lbl = tk.Label(
            llm_box,
            text=self.llm_summary_text,
            justify=tk.LEFT,
            wraplength=340,
            bg="#ffffff",
            fg="#24292f",
            relief=tk.FLAT,
            padx=6,
            pady=5,
            font=("Sans", 8),
            anchor="w",
        )
        self.llm_summary_lbl.pack(fill=tk.X)

        tk.Label(right_panel, text="이벤트 감지 로그 & 자동 캡처", font=("Sans", 10, "bold"), bg="#f6f8fa").pack(anchor="w")
        self.log_box = scrolledtext.ScrolledText(right_panel, height=6, font=("Monospace", 8))
        self.log_box.pack(fill=tk.BOTH, expand=True, pady=(3, 0))
        self._append_log(f"시스템 시작 (Camera: {self.device})")
        if self.config_loaded:
            self._append_log(f"저장된 설정 불러옴: {os.path.basename(CONFIG_PATH)}")
        self._append_log(f"스냅샷 저장 경로: {SNAPSHOT_DIR}")


    def _build_tuning_panel(self, parent: tk.Widget):
        box = tk.LabelFrame(
            parent,
            text="민감도 / 임계값 실시간 튜닝",
            font=("Sans", 9, "bold"),
            bg="#f6f8fa",
            fg="#24292f",
            padx=6,
            pady=4,
        )
        box.pack(fill=tk.X, pady=(2, 6))

        self.tune_vars = {}
        self.tune_lbls = {}
        specs = [
            ("fall_angle", "쓰러짐 각도(°)", 30.0, 80.0, 1.0, "{:.0f}°"),
            ("fall_aspect", "쓰러짐 가로비", 0.85, 1.80, 0.05, "{:.2f}"),
            ("scream_mult", "비명 음압배수", 2.0, 9.0, 0.5, "{:.1f}x"),
            ("scream_hf", "비명 고주파비", 0.20, 0.70, 0.02, "{:.2f}"),
            ("fight_dist", "다툼 근접거리", 0.30, 0.90, 0.05, "{:.2f}"),
            ("fight_score", "다툼 판별점수", 1.0, 3.5, 0.5, "{:.1f}"),
            ("loud_mult", "충격음 배수", 1.5, 6.0, 0.1, "{:.1f}x"),
            ("loud_rms_min", "충격음 최소RMS", 300.0, 2500.0, 50.0, "{:.0f}"),
        ]

        for row_idx, (key, label_txt, vmin, vmax, step, fmt) in enumerate(specs):
            tk.Label(box, text=label_txt, font=("Sans", 8), bg="#f6f8fa", anchor="w").grid(
                row=row_idx, column=0, sticky="w", padx=(0, 4)
            )
            var = tk.DoubleVar(value=self.thresholds[key])
            self.tune_vars[key] = var
            val_lbl = tk.Label(
                box,
                text=fmt.format(self.thresholds[key]),
                font=("Monospace", 8, "bold"),
                bg="#f6f8fa",
                width=5,
                anchor="e",
            )
            val_lbl.grid(row=row_idx, column=2, sticky="e")
            self.tune_lbls[key] = (val_lbl, fmt)

            def _on_slide(val_str, k=key, lbl=val_lbl, f=fmt):
                v = float(val_str)
                lbl.configure(text=f.format(v))
                with self.state_lock:
                    self.thresholds[k] = v
                self._schedule_save_config()

            scl = tk.Scale(
                box,
                from_=vmin,
                to=vmax,
                resolution=step,
                orient=tk.HORIZONTAL,
                variable=var,
                showvalue=False,
                length=165,
                sliderlength=12,
                width=10,
                bg="#f6f8fa",
                highlightthickness=0,
                command=_on_slide,
            )
            scl.grid(row=row_idx, column=1, sticky="ew")

        box.columnconfigure(1, weight=1)
        reset_btn = tk.Button(
            box,
            text="기본값 복원",
            command=self.reset_thresholds,
            bg="#eaeef2",
            fg="#24292f",
            font=("Sans", 8),
            pady=1,
        )
        reset_btn.grid(row=len(specs), column=0, columnspan=3, sticky="e", pady=(2, 0))

    def reset_thresholds(self):
        with self.state_lock:
            self.thresholds = dict(DEFAULT_THRESHOLDS)
        for k, v in DEFAULT_THRESHOLDS.items():
            if k in self.tune_vars:
                self.tune_vars[k].set(v)
            if k in self.tune_lbls:
                lbl, fmt = self.tune_lbls[k]
                lbl.configure(text=fmt.format(v))
        self._save_config()
        self._append_log("민감도 임계값을 기본값으로 복원하고 저장했습니다.")

    def toggle_sound(self):
        self.sound_enabled = not self.sound_enabled
        if self.sound_enabled:
            self.sound_btn.configure(text="경고음: ON", bg="#1f6feb")
            self._append_log("스피커 경고음 출력 활성화")
        else:
            self.sound_btn.configure(text="경고음: OFF", bg="#6e7781")
            self._append_log("스피커 경고음 출력 음소거")
        self._save_config()

    def test_alarm_sound(self):
        self._append_log(f"스피커 경고음 테스트 출력 ({self.audio_playback_device})")
        self.beeper.play_alarm("TEST", enabled=True, cooldown=0.3)

    def toggle_save_mode(self):
        with self.state_lock:
            self.save_mode = "always" if self.save_mode == "event" else "event"
            mode = self.save_mode
        if mode == "always":
            self.save_mode_btn.configure(text="저장: 항상", bg="#9a6700")
            self._append_log("[저장] 모드 변경: 항상 저장 (영상 10초 MP4 + 음성 10초 연속 암호화 저장)")
        else:
            self.save_mode_btn.configure(text="저장: 이벤트", bg="#444c56")
            self._append_log("[저장] 모드 변경: 이벤트 발생 시만 저장")
        self._save_config()

    def _on_capture_device_change(self, selected_label: str):
        dev_id = next((did for did, lbl in self.capture_devices if lbl == selected_label), "auto")
        new_cap = None if dev_id == "auto" else dev_id
        if new_cap == self.audio_capture_device:
            return
        self.audio_capture_device = new_cap
        self.audio_restart_event.set()
        self._save_config()
        self._append_log(f"[오디오] Record 장치 변경: {selected_label}")

    def _on_playback_device_change(self, selected_label: str):
        dev_id = next((did for did, lbl in self.playback_devices if lbl == selected_label), "plughw:2,0")
        if dev_id == self.audio_playback_device:
            return
        self.audio_playback_device = dev_id
        self.beeper.playback_device = dev_id
        self._save_config()
        self._append_log(f"[오디오] Play 장치 변경: {selected_label}")

    def _refresh_audio_menus(self):
        self.capture_devices = list_alsa_devices("capture")
        self.playback_devices = list_alsa_devices("playback")

        cap_id = self.audio_capture_device if self.audio_capture_device else "auto"
        if not any(d[0] == cap_id for d in self.capture_devices):
            self.capture_devices.append((cap_id, f"{cap_id} (사용자 지정)"))
        cap_label = next(lbl for did, lbl in self.capture_devices if did == cap_id)

        play_id = self.audio_playback_device or "plughw:2,0"
        if not any(d[0] == play_id for d in self.playback_devices):
            self.playback_devices.append((play_id, f"{play_id} (사용자 지정)"))
        play_label = next(lbl for did, lbl in self.playback_devices if did == play_id)

        cap_menu = self.cap_menu["menu"]
        cap_menu.delete(0, "end")
        for _, lbl in self.capture_devices:
            cap_menu.add_command(label=lbl, command=lambda v=lbl: (self.cap_dev_var.set(v), self._on_capture_device_change(v)))
        self.cap_dev_var.set(cap_label)

        play_menu = self.play_menu["menu"]
        play_menu.delete(0, "end")
        for _, lbl in self.playback_devices:
            play_menu.add_command(label=lbl, command=lambda v=lbl: (self.play_dev_var.set(v), self._on_playback_device_change(v)))
        self.play_dev_var.set(play_label)
        self._append_log("[오디오] Record / Play 디바이스 목록을 새로고침했습니다.")

    def _make_status_card(self, parent: tk.Widget, title: str, initial_state: str) -> dict:
        frame = tk.Frame(parent, bg="#ffffff", relief=tk.RIDGE, bd=1, padx=8, pady=4)
        frame.pack(fill=tk.X, pady=2)
        top = tk.Frame(frame, bg="#ffffff")
        top.pack(fill=tk.X)
        title_lbl = tk.Label(top, text=title, font=("Sans", 9, "bold"), bg="#ffffff", fg="#24292f")
        title_lbl.pack(side=tk.LEFT)
        badge_lbl = tk.Label(top, text=initial_state, font=("Sans", 8, "bold"), bg="#dafbe1", fg="#1a7f37", padx=6, pady=1)
        badge_lbl.pack(side=tk.RIGHT)
        detail_lbl = tk.Label(frame, text="이상 징후 없음", font=("Sans", 8), bg="#ffffff", fg="#57606a", anchor="w")
        detail_lbl.pack(fill=tk.X, pady=(1, 0))
        return {"frame": frame, "badge": badge_lbl, "detail": detail_lbl}

    def _append_log(self, msg: str):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}\n"
        self.recent_logs.append(line.strip())
        if not self.running:
            return
        try:
            self._ui_log_queue.put_nowait(line)
        except queue.Full:
            try:
                self._ui_log_queue.get_nowait()
                self._ui_log_queue.put_nowait(line)
            except Exception:
                pass

    def _set_llm_summary(self, text: str):
        self.llm_summary_text = text
        if not self.running:
            return
        try:
            self._ui_llm_queue.put_nowait((text, bool(self.llm_busy)))
        except queue.Full:
            try:
                self._ui_llm_queue.get_nowait()
                self._ui_llm_queue.put_nowait((text, bool(self.llm_busy)))
            except Exception:
                pass

    def _query_local_llm(self, prompt_text: str) -> str:
        payload = json.dumps({
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "당신은 빌딩 엘리베이터 안전 관제 AI입니다. "
                        "입력된 센서 경보, 인원 수, 스냅샷 파일명, 최근 로그를 바탕으로 "
                        "관제실 근무자에게 전달할 상황 요약과 즉시 조치 권고를 한국어 2~3문장으로 간결하게 작성하세요."
                    ),
                },
                {"role": "user", "content": prompt_text},
            ],
            "max_tokens": 160,
        }, ensure_ascii=False).encode("utf-8")

        conn = http.client.HTTPConnection(LLM_HOST, LLM_PORT, timeout=45)
        try:
            conn.request("POST", LLM_ENDPOINT, body=payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}")
            chunks = []
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data: "):
                    continue
                obj = json.loads(line[6:])
                if obj.get("delta"):
                    chunks.append(obj["delta"])
                if obj.get("done"):
                    break
            return "".join(chunks).strip()
        finally:
            conn.close()

    def _trigger_llm_summary(self, event_type: str, detail: str, snapshot_files: list[str], cooldown: float = 8.0):
        now = time.time()
        if now - self.last_llm_time.get(event_type, 0.0) < cooldown:
            return
        if self.llm_busy:
            return
        self.last_llm_time[event_type] = now
        self.llm_busy = True

        with self.state_lock:
            person_cnt = len(self.latest_persons)
            rms = self.current_rms
            base_rms = self.baseline_rms
            hf_ratio = self.high_freq_ratio
            fall_on = now < self.fall_hold_until
            scream_on = now < self.scream_hold_until
            fight_on = now < self.fight_hold_until

        logs_snapshot = "\n".join(list(self.recent_logs)[-8:])
        ts_human = time.strftime("%Y-%m-%d %H:%M:%S")
        event_names = {"FALL": "쓰러짐(응급 낙상)", "SCREAM": "비명/고성", "FIGHT": "폭행/다툼"}
        ev_label = event_names.get(event_type, event_type)

        prompt_text = (
            f"- 발생시각: {ts_human}\n"
            f"- 주 경보유형: {ev_label} ({detail})\n"
            f"- 동시 활성경보: 쓰러짐={fall_on}, 비명={scream_on}, 다툼={fight_on}\n"
            f"- 현재 탑승인원: {person_cnt}명 | 음압 RMS={rms:.0f}(기준 {base_rms:.0f}), 고주파비={hf_ratio*100:.0f}%\n"
            f"- 저장 스냅샷: {', '.join(snapshot_files) if snapshot_files else '없음'}\n"
            f"- 최근 이벤트 로그:\n{logs_snapshot}"
        )

        self._set_llm_summary(f"[{time.strftime('%H:%M:%S')}] {ev_label} 감지 — 로컬 LLM 상황 분석 중...")

        def _worker():
            t0 = time.time()
            try:
                summary = self._query_local_llm(prompt_text)
                if not summary:
                    summary = f"{ev_label} 경보가 감지되었습니다. 저장된 스냅샷({', '.join(snapshot_files)})을 즉시 확인하세요."
                dt = time.time() - t0
                header = f"[{time.strftime('%H:%M:%S')} | {ev_label} | {dt:.1f}s]"
                self._set_llm_summary(f"{header}\n{summary}")
                self._append_log(f"[LLM 요약] {summary.replace(chr(10), ' ')}")

                record = {
                    "timestamp": ts_human,
                    "event_type": event_type,
                    "detail": detail,
                    "person_count": person_cnt,
                    "snapshots": snapshot_files,
                    "summary": summary,
                    "elapsed_sec": round(dt, 2),
                }
                with open(LLM_REPORTS_PATH, "a", encoding="utf-8") as rf:
                    rf.write(json.dumps(record, ensure_ascii=False) + "\n")
            except Exception as e:
                fallback = f"[{time.strftime('%H:%M:%S')}] {ev_label} 경보 발생 ({detail}) — LLM 응답 지연({e})"
                self._set_llm_summary(fallback)
                self._append_log(f"[LLM 오류] {e}")
            finally:
                self.llm_busy = False

        threading.Thread(target=_worker, daemon=True).start()

    def test_llm_summary(self):
        if self.llm_busy:
            self._append_log("[LLM 테스트] 이미 요약 생성이 진행 중입니다.")
            return

        ts_sample = time.strftime("%Y%m%d_%H%M%S")
        sample_snaps = [
            f"{ts_sample}_FALL_before.jpg",
            f"{ts_sample}_FALL_now.jpg",
            f"{ts_sample}_FALL_after.jpg",
        ]
        sample_detail = "종횡비=1.78, 상체기울기=74° (시연용 샘플 경보)"
        self._append_log("[LLM 테스트] 샘플 쓰러짐 경보로 로컬 LLM 요약 요청")
        self._trigger_llm_summary(
            event_type="FALL",
            detail=sample_detail,
            snapshot_files=sample_snaps,
            cooldown=0.0,
        )

    def _on_canvas_resize(self, event):
        if event.width > 10 and event.height > 10:
            self.view_w = event.width
            self.view_h = event.height

    def toggle_ai(self):
        self.ai_enabled = not self.ai_enabled
        if self.ai_enabled:
            self.ai_btn.configure(text="AI 감지: ON", bg="#2ea043")
            self._append_log("AI 감지 활성화")
        else:
            self.ai_btn.configure(text="AI 감지: OFF", bg="#6e7781")
            with self.state_lock:
                self.latest_persons = []
                self.fall_hold_until = 0.0
                self.fight_hold_until = 0.0
            self._append_log("AI 감지 일시정지")


    def _start_pipelines(self):
        os.makedirs(SNAPSHOT_DIR, exist_ok=True)
        gst_cmd = [
            "gst-launch-1.0",
            "-q",
            "v4l2src", f"device={self.device}",
            "!", f"image/jpeg,width={WIDTH},height={HEIGHT},framerate={FPS}/1",
            "!", "jpegdec",
            "!", "videoconvert",
            "!", f"video/x-raw,format=RGB,width={WIDTH},height={HEIGHT}",
            "!", "fdsink", "fd=1",
        ]
        self.proc = subprocess.Popen(
            gst_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=FRAME_BYTES * 2,
        )
        threading.Thread(target=self._read_frames, daemon=True).start()
        threading.Thread(target=self._npu_worker, daemon=True).start()
        threading.Thread(target=self._audio_worker, daemon=True).start()
        threading.Thread(target=self._stt_worker, daemon=True).start()
        threading.Thread(target=self._continuous_save_worker, daemon=True).start()
        self.root.after(20, self._update_ui)

    def _encode_frames_to_mp4(self, raw_frames: list[bytes], fps: int = 10) -> bytes | None:
        if not raw_frames:
            return None
        tmp_mp4 = f"/dev/shm/sl1680_clip_{os.getpid()}_{threading.get_ident()}.mp4"
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{WIDTH}x{HEIGHT}",
            "-r", str(fps),
            "-i", "pipe:0",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            tmp_mp4,
        ]
        proc = None
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            assert proc.stdin is not None
            for raw in raw_frames:
                proc.stdin.write(raw)
            proc.stdin.close()
            proc.wait(timeout=20)
            if proc.returncode == 0 and os.path.exists(tmp_mp4):
                with open(tmp_mp4, "rb") as f:
                    return f.read()
        except Exception:
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=3)
                except Exception:
                    pass
        finally:
            try:
                if os.path.exists(tmp_mp4):
                    os.remove(tmp_mp4)
            except OSError:
                pass
        return None

    def _flush_mp4_async(self, raw_frames: list[bytes], filename: str, event_type: str, ts: float, fps: int = 10):
        def _job():
            if self.media_vault is None:
                return
            mp4_bytes = self._encode_frames_to_mp4(raw_frames, fps=fps)
            if mp4_bytes:
                try:
                    self.media_vault.save_mp4_bytes(
                        mp4_bytes=mp4_bytes,
                        filename=filename,
                        event_type=event_type,
                        ts=ts,
                    )
                except Exception:
                    pass

        threading.Thread(target=_job, daemon=True).start()

    def _continuous_save_worker(self):
        """'저장: 항상' 모드일 때 10fps로 10초(100프레임) 단위 MP4 클립을 /mnt/storage에 암호화 저장"""
        cont_frames: list[bytes] = []
        last_sample = 0.0
        clip_start_ts = 0.0
        while self.running:
            with self.state_lock:
                mode = self.save_mode
            if mode != "always" or self.media_vault is None:
                if len(cont_frames) >= 5:
                    ts_str = time.strftime("%Y%m%d_%H%M%S", time.localtime(clip_start_ts or time.time()))
                    self._flush_mp4_async(list(cont_frames), f"{ts_str}_CONT.mp4", "CONTINUOUS", clip_start_ts or time.time(), fps=10)
                cont_frames.clear()
                clip_start_ts = 0.0
                time.sleep(0.25)
                continue

            now = time.time()
            if (now - last_sample) < 0.1:
                time.sleep(0.02)
                continue
            with self.frame_lock:
                raw = self.latest_frame
            if raw is None:
                time.sleep(0.05)
                continue

            last_sample = now
            if not cont_frames:
                clip_start_ts = now
            cont_frames.append(raw)

            if len(cont_frames) >= 100:  # 10초 @ 10fps
                ts_str = time.strftime("%Y%m%d_%H%M%S", time.localtime(clip_start_ts))
                self._flush_mp4_async(list(cont_frames), f"{ts_str}_CONT.mp4", "CONTINUOUS", clip_start_ts, fps=10)
                cont_frames.clear()
                clip_start_ts = 0.0

    def _read_frames(self):
        stdout = self.proc.stdout
        while self.running and stdout is not None:
            buf = bytearray()
            while len(buf) < FRAME_BYTES:
                chunk = stdout.read(FRAME_BYTES - len(buf))
                if not chunk:
                    return
                buf.extend(chunk)
            raw = bytes(buf)
            now = time.time()
            with self.frame_lock:
                self.latest_frame = raw
                self.ai_input_frame = raw
                self.frame_ring.append((now, raw))

    def _save_enc_jpeg(self, jpg_path: str, event_type: str, ts_str: str):
        if self.media_vault is None:
            return
        try:
            with open(jpg_path, "rb") as f:
                jpeg_bytes = f.read()
            self.media_vault.save_jpeg_bytes(
                jpeg_bytes=jpeg_bytes,
                filename=os.path.basename(jpg_path),
                event_type=event_type,
            )
        except Exception:
            pass

    def _capture_event_snapshots(self, event_type: str, detail: str, cooldown: float = 4.0):
        now = time.time()
        last_t = self.last_snapshot_time.get(event_type, 0.0)
        if event_type != "MANUAL" and (now - last_t) < cooldown:
            return
        self.last_snapshot_time[event_type] = now

        with self.frame_lock:
            ring_copy = list(self.frame_ring)
            curr_raw = self.latest_frame

        if curr_raw is None and not ring_copy:
            return

        ts_str = time.strftime("%Y%m%d_%H%M%S")
        saved_files = []
        # 이벤트 직전 프레임 (링버퍼 앞쪽)
        if len(ring_copy) >= 10:
            before_raw = ring_copy[0][1]
            p_before = os.path.join(SNAPSHOT_DIR, f"{ts_str}_{event_type}_before.jpg")
            Image.frombytes("RGB", (WIDTH, HEIGHT), before_raw).save(p_before, quality=90)
            self._save_enc_jpeg(p_before, event_type, ts_str)
            saved_files.append(os.path.basename(p_before))

        # 이벤트 발생 시점 프레임
        now_raw = curr_raw if curr_raw is not None else ring_copy[-1][1]
        p_now = os.path.join(SNAPSHOT_DIR, f"{ts_str}_{event_type}_now.jpg")
        Image.frombytes("RGB", (WIDTH, HEIGHT), now_raw).save(p_now, quality=90)
        self._save_enc_jpeg(p_now, event_type, ts_str)
        saved_files.append(os.path.basename(p_now))

        # 0.7초 후 사후 프레임 비동기 저장 + 이벤트 MP4 클립 생성
        def _save_after():
            post_frames: list[bytes] = []
            for step in range(15):
                if not self.running:
                    return
                time.sleep(0.1)
                with self.frame_lock:
                    fr = self.latest_frame
                if fr is not None:
                    post_frames.append(fr)
                if step == 6:
                    all_files = list(saved_files)
                    if fr is not None:
                        p_after = os.path.join(SNAPSHOT_DIR, f"{ts_str}_{event_type}_after.jpg")
                        Image.frombytes("RGB", (WIDTH, HEIGHT), fr).save(p_after, quality=90)
                        self._save_enc_jpeg(p_after, event_type, ts_str)
                        all_files.append(os.path.basename(p_after))
                        self._append_log(f"[{event_type}] 캡처 완료: {', '.join(all_files)} ({detail})")
                    if event_type != "MANUAL":
                        self._trigger_llm_summary(event_type, detail, all_files)

            if self.media_vault is not None:
                pre_frames = [r for _, r in ring_copy[::3]]
                clip_frames = pre_frames + post_frames
                if len(clip_frames) >= 5:
                    self._flush_mp4_async(clip_frames, f"{ts_str}_{event_type}.mp4", event_type, now, fps=10)

        threading.Thread(target=_save_after, daemon=True).start()


    def _npu_worker(self):
        while self.running:
            if not self.ai_enabled:
                time.sleep(0.05)
                continue
            with self.frame_lock:
                raw = self.ai_input_frame
                self.ai_input_frame = None
            if raw is None:
                time.sleep(0.01)
                continue

            t0 = time.time()
            try:
                img = Image.frombytes("RGB", (WIDTH, HEIGHT), raw)
                img.save(TMP_FRAME_PATH, format="JPEG", quality=85)
                items = run_synap_pose(TMP_FRAME_PATH, POSE_CONF_THRESH)
            except Exception as e:
                self._append_log(f"[NPU] 추론 경고: {e}")
                time.sleep(0.05)
                continue
            dt_ms = (time.time() - t0) * 1000.0

            with self.state_lock:
                th = dict(self.thresholds)

            persons = [
                analyze_pose_person(it, fall_aspect=th["fall_aspect"], fall_angle=th["fall_angle"])
                for it in items
            ]
            now = time.time()

            trigger_fall_detail = None
            trigger_fight_detail = None
            sound_on = self.sound_enabled

            with self.state_lock:
                scream_active = now < self.scream_hold_until
                loud_noise_active = now < self.loud_noise_hold_until
                hostile_kw = self.hostile_keyword if now < self.hostile_hold_until else ""
                is_fight, fight_reason = analyze_fight(
                    persons,
                    self.prev_centers,
                    scream_active,
                    loud_noise_active=loud_noise_active,
                    hostile_keyword=hostile_kw,
                    fight_dist=th["fight_dist"],
                    fight_score=th["fight_score"],
                )
                self.prev_centers = [p["center"] for p in persons]
                self.latest_persons = persons
                self.last_npu_ms = dt_ms

                fall_persons = [p for p in persons if p["is_fall"]]
                if fall_persons:
                    was_active = now < self.fall_hold_until
                    self.fall_hold_until = now + 2.5
                    self.fall_detail = fall_persons[0]["fall_reason"]
                    if not was_active:
                        trigger_fall_detail = self.fall_detail

                if is_fight:
                    was_active = now < self.fight_hold_until
                    self.fight_hold_until = now + 2.5
                    self.fight_detail = fight_reason
                    if not was_active:
                        trigger_fight_detail = self.fight_detail

            if trigger_fall_detail is not None:
                self._append_log(f"[경보] 쓰러짐 감지! ({trigger_fall_detail})")
                self._capture_event_snapshots("FALL", trigger_fall_detail)
                self.beeper.play_alarm("FALL", enabled=sound_on)

            if trigger_fight_detail is not None:
                self._append_log(f"[경보] 다툼 감지! ({trigger_fight_detail})")
                self._capture_event_snapshots("FIGHT", trigger_fight_detail)
                self.beeper.play_alarm("FIGHT", enabled=sound_on)

    def _stt_worker(self):
        if SenseVoiceSTT is None:
            with self.state_lock:
                self.stt_status = "SenseVoice 모듈 없음"
            self._append_log("[STT] SenseVoiceSTT 임포트 실패 (음압 비명 감지만 동작)")
            return

        try:
            with self.state_lock:
                self.stt_status = "SenseVoice 모델 로딩 중..."
            stt = SenseVoiceSTT(language="auto", num_threads=2)
            with self.state_lock:
                self.stt_status = "구조요청 음성인식 활성"
            self._append_log("[STT] SenseVoice Small 한국어/영어 구조요청 인식 준비 완료")
        except Exception as e:
            with self.state_lock:
                self.stt_status = f"STT 로드 오류"
            self._append_log(f"[STT] 모델 초기화 실패: {e}")
            return

        while self.running:
            try:
                audio_f32 = self.stt_queue.get(timeout=0.3)
            except queue.Empty:
                continue
            if not self.running:
                break
            try:
                res = stt.transcribe_audio(audio_f32, 16000)
                text = res.get("text", "").strip()
                cleaned = re.sub(r"[\s\.,!\?~…·\-]+", "", text)
                if not cleaned:
                    continue

                kw = match_distress_keyword(text)
                h_kw = match_hostile_keyword(text)
                now = time.time()
                with self.state_lock:
                    self.last_stt_text = text[:24]
                    if kw is not None:
                        was_active = now < self.scream_hold_until
                        self.scream_hold_until = now + 3.0
                        self.scream_detail = f"구조요청('{kw}'): \"{text[:22]}\""
                    else:
                        was_active = True

                    if h_kw is not None:
                        was_hostile = now < self.hostile_hold_until
                        self.hostile_hold_until = now + 3.5
                        self.hostile_keyword = h_kw
                    else:
                        was_hostile = True

                if kw is not None:
                    if not was_active:
                        self._append_log(f"[경보] 구조요청 음성 감지! 키워드='{kw}' / 인식문장=\"{text}\"")
                        self._capture_event_snapshots("SCREAM", f"구조요청('{kw}'): {text}")
                        self.beeper.play_alarm("SCREAM", enabled=self.sound_enabled)
                elif h_kw is not None:
                    if not was_hostile:
                        self._append_log(f"[다툼단서] 욕설/폭언 감지! 키워드='{h_kw}' / 인식문장=\"{text}\"")
                else:
                    self._append_log(f"[STT] 발화: \"{text}\" ({res.get('infer_ms', 0)}ms)")
            except Exception as e:
                self._append_log(f"[STT] 추론 오류: {e}")

    def _audio_worker(self):
        if AlsaVadStreamer is None:
            with self.state_lock:
                self.audio_status = "오디오 모듈 로드 실패"
            self._append_log("[오디오] AlsaVadStreamer 임포트 실패 (비전 전용 모드)")
            return

        while self.running:
            self.audio_restart_event.clear()
            streamer = None
            try:
                with self.state_lock:
                    self.audio_status = "마이크 연결 중..."
                streamer = AlsaVadStreamer(sample_rate=16000, chunk_ms=80, device=self.audio_capture_device)
                streamer.start()
                thresh = streamer.calibrate_noise_floor(duration_sec=1.0)
                base = max(thresh / 3.0, 220.0)
                with self.state_lock:
                    self.baseline_rms = base
                    self.audio_status = f"card {streamer.card_idx} ({streamer.card_id}) 활성"
                self._append_log(f"[오디오] Record 장치 연결 완료: plughw:{streamer.card_idx},0 ({streamer.card_id}, 기준 RMS={base:.0f})")

                # VAD 발화 버퍼링 상태 (stt_npu_demo와 동일한 80ms 청크 기반 구조요청 발화 추출)
                pre_roll = collections.deque(maxlen=5)  # 0.4s
                speech_chunks: list[np.ndarray] = []
                in_speech = False
                silence_chunks = 0
                voiced_chunks = 0
                collected_samples = 0
                min_speech_samples = int(16000 * 0.5)
                max_speech_samples = int(16000 * 6.0)
                silence_limit_chunks = 8  # 0.64s 무음 시 발화 종료 후 STT 전달
                cont_audio_chunks: list[np.ndarray] = []
                cont_audio_samples = 0
                cont_audio_limit = 16000 * 10  # '항상' 모드 10초 단위 연속 음성 저장

                while self.running and not self.audio_restart_event.is_set():
                    chunk = streamer.read_chunk()
                    if chunk is None:
                        continue
                    with self.state_lock:
                        sm = self.thresholds["scream_mult"]
                        shf = self.thresholds["scream_hf"]
                        lm = self.thresholds["loud_mult"]
                        lrms = self.thresholds["loud_rms_min"]
                        cur_save_mode = self.save_mode
                    if cur_save_mode == "always" and self.media_vault is not None:
                        cont_audio_chunks.append(chunk)
                        cont_audio_samples += len(chunk)
                        if cont_audio_samples >= cont_audio_limit:
                            try:
                                pcm_cont = np.concatenate(cont_audio_chunks)
                                clip_name = f"{time.strftime('%Y%m%d_%H%M%S')}_CONT.wav"
                                self.media_vault.save_pcm_clip(
                                    pcm_cont.tobytes(),
                                    filename=clip_name,
                                    event_type="CONTINUOUS",
                                    sample_rate=16000,
                                )
                            except Exception:
                                pass
                            cont_audio_chunks.clear()
                            cont_audio_samples = 0
                    elif cont_audio_chunks:
                        cont_audio_chunks.clear()
                        cont_audio_samples = 0
                    is_scream, rms, high_ratio, peak_freq = analyze_scream_chunk(
                        chunk, self.baseline_rms, scream_mult=sm, scream_hf=shf
                    )
                    now = time.time()
                    trigger_scream_detail = None
                    with self.state_lock:
                        self.current_rms = rms
                        self.high_freq_ratio = high_ratio
                        if not is_scream and rms < self.baseline_rms * 2.2:
                            self.baseline_rms = 0.96 * self.baseline_rms + 0.04 * max(rms, 180.0)
                        vad_gate = max(self.baseline_rms * 1.45, 220.0)
                        loud_gate = max(self.baseline_rms * lm, lrms)
                        if rms >= loud_gate:
                            self.loud_noise_hold_until = now + 2.5
                        if is_scream:
                            was_active = now < self.scream_hold_until
                            self.scream_hold_until = now + 2.5
                            self.scream_detail = f"비명음 RMS={rms:.0f}, 고주파={high_ratio*100:.0f}%, {peak_freq:.0f}Hz"
                            if not was_active:
                                trigger_scream_detail = self.scream_detail
                    if trigger_scream_detail is not None:
                        self._append_log(f"[경보] 비명/고성 감지! ({trigger_scream_detail})")
                        self._capture_event_snapshots("SCREAM", trigger_scream_detail)
                        self.beeper.play_alarm("SCREAM", enabled=self.sound_enabled)

                    # 발화 구간 추출 후 SenseVoice STT 큐로 비동기 전달
                    is_voiced = rms >= vad_gate
                    if not in_speech:
                        pre_roll.append(chunk)
                        if is_voiced:
                            in_speech = True
                            silence_chunks = 0
                            voiced_chunks = 1
                            speech_chunks = list(pre_roll)
                            collected_samples = sum(len(c) for c in speech_chunks)
                            pre_roll.clear()
                    else:
                        speech_chunks.append(chunk)
                        collected_samples += len(chunk)
                        if is_voiced:
                            silence_chunks = 0
                            voiced_chunks += 1
                        else:
                            silence_chunks += 1

                        if silence_chunks >= silence_limit_chunks or collected_samples >= max_speech_samples:
                            in_speech = False
                            if collected_samples >= min_speech_samples and voiced_chunks >= 3:
                                pcm_i16 = np.concatenate(speech_chunks)
                                if self.media_vault is not None and (is_scream or rms >= loud_gate):
                                    try:
                                        ev_name = "SCREAM" if is_scream else "LOUD"
                                        clip_name = f"{time.strftime('%Y%m%d_%H%M%S')}_{ev_name}.wav"
                                        self.media_vault.save_pcm_clip(
                                            pcm_i16.tobytes(),
                                            filename=clip_name,
                                            event_type=ev_name,
                                            sample_rate=16000,
                                        )
                                    except Exception:
                                        pass
                                audio_f32 = pcm_i16.astype(np.float32) / 32768.0
                                if self.stt_queue.full():
                                    try:
                                        self.stt_queue.get_nowait()
                                    except queue.Empty:
                                        pass
                                try:
                                    self.stt_queue.put_nowait(audio_f32)
                                except queue.Full:
                                    pass
                            speech_chunks.clear()
                            collected_samples = 0
                            silence_chunks = 0
                            voiced_chunks = 0
            except Exception as e:
                with self.state_lock:
                    self.audio_status = f"마이크 오류: {e}"
                self._append_log(f"[오디오] 경고: {e}")
                if self.running and not self.audio_restart_event.is_set():
                    self.audio_restart_event.wait(timeout=2.0)
            finally:
                if streamer is not None:
                    streamer.close()


    def _draw_overlays(self, img: Image.Image, persons: list[dict], fight_active: bool) -> Image.Image:
        draw = ImageDraw.Draw(img)
        for idx, p in enumerate(persons, start=1):
            x, y, w, h = p["bbox"]
            is_fall = p["is_fall"]
            color = (255, 59, 48) if is_fall else ((255, 149, 0) if fight_active else (46, 204, 113))
            draw.rectangle([x, y, x + w, y + h], outline=color, width=3)

            tag = f"P{idx} FALL" if is_fall else f"P{idx} ({p['conf']:.2f})"
            draw.rectangle([x, max(0, y - 16), x + len(tag) * 7 + 8, max(16, y)], fill=color)
            draw.text((x + 4, max(2, y - 14)), tag, fill=(255, 255, 255), font=self.font)

            pts = p["points"]
            for i1, i2 in SKELETON_EDGES:
                if i1 < len(pts) and i2 < len(pts):
                    if pts[i1].get("visibility", 0) >= KP_VIS_THRESH and pts[i2].get("visibility", 0) >= KP_VIS_THRESH:
                        draw.line(
                            [(pts[i1]["x"], pts[i1]["y"]), (pts[i2]["x"], pts[i2]["y"])],
                            fill=(0, 229, 255),
                            width=2,
                        )
            for kp in pts:
                if kp.get("visibility", 0) >= KP_VIS_THRESH:
                    kx, ky = kp["x"], kp["y"]
                    draw.ellipse([kx - 3, ky - 3, kx + 3, ky + 3], fill=(255, 234, 0), outline=(0, 0, 0))
        return img

    def _set_card_state(self, card: dict, active: bool, detail_text: str):
        if active:
            card["frame"].configure(bg="#ffebe9")
            card["badge"].configure(text="경보 감지", bg="#cf222e", fg="white")
            card["detail"].configure(text=detail_text or "이상 징후 발생", bg="#ffebe9", fg="#82071e")
        else:
            card["frame"].configure(bg="#ffffff")
            card["badge"].configure(text="정상", bg="#dafbe1", fg="#1a7f37")
            card["detail"].configure(text="이상 징후 없음", bg="#ffffff", fg="#57606a")

    def _update_ui(self):
        if not self.running:
            return
        while True:
            try:
                line = self._ui_log_queue.get_nowait()
                self.log_box.insert(tk.END, line)
                self.log_box.see(tk.END)
            except queue.Empty:
                break
        while True:
            try:
                llm_txt, busy = self._ui_llm_queue.get_nowait()
                if hasattr(self, "llm_summary_lbl"):
                    self.llm_summary_lbl.configure(text=llm_txt)
                if hasattr(self, "llm_test_btn"):
                    if busy:
                        self.llm_test_btn.configure(text="분석 중...", state=tk.DISABLED, bg="#6e7781")
                    else:
                        self.llm_test_btn.configure(text="LLM 요약 테스트", state=tk.NORMAL, bg="#0969da")
            except queue.Empty:
                break
        now = time.time()
        with self.frame_lock:
            raw = self.latest_frame
        with self.state_lock:
            persons = list(self.latest_persons)
            npu_ms = self.last_npu_ms
            fall_on = now < self.fall_hold_until
            fight_on = now < self.fight_hold_until
            scream_on = now < self.scream_hold_until
            fall_det = self.fall_detail
            fight_det = self.fight_detail
            scream_det = self.scream_detail
            aud_stat = self.audio_status
            stt_stat = self.stt_status
            last_stt = self.last_stt_text
            rms = self.current_rms
            base_rms = self.baseline_rms
            hf_ratio = self.high_freq_ratio

        alerts = []
        if fall_on:
            alerts.append("쓰러짐(FALL)")
        if scream_on:
            alerts.append("비명/구조요청(SCREAM)")
        if fight_on:
            alerts.append("다툼(FIGHT)")

        if alerts:
            self.banner_var.set(f"⚠ 엘리베이터 비상 경보: {' + '.join(alerts)} 감지!")
            self.banner_label.configure(bg="#cf222e")
        else:
            self.banner_var.set(f"정상 모니터링 중 (탑승 인원: {len(persons)}명)")
            self.banner_label.configure(bg="#1f6feb")

        self._set_card_state(self.card_fall, fall_on, fall_det)
        self._set_card_state(self.card_scream, scream_on, scream_det)
        self._set_card_state(self.card_fight, fight_on, fight_det)

        stt_line = f"STT: {stt_stat}" + (f" ({last_stt})" if last_stt else "")
        self.info_label.configure(
            text=(
                f"인원: {len(persons)}명 | NPU Pose: {npu_ms:.1f} ms\n"
                f"오디오: {aud_stat} | {stt_line}\n"
                f"음압 RMS: {rms:.0f} (기준 {base_rms:.0f}) | 고주파비: {hf_ratio*100:.0f}%"
            )
        )

        if raw is not None:
            img = Image.frombytes("RGB", (WIDTH, HEIGHT), raw)
            if self.ai_enabled:
                img = self._draw_overlays(img, persons, fight_on)
            if alerts:
                d = ImageDraw.Draw(img)
                d.rectangle([2, 2, WIDTH - 3, HEIGHT - 3], outline=(255, 59, 48), width=6)
            # 캔버스 크기에 맞춰 원본 4:3 비율 유지하며 스케일링 (하단 버튼 영역 침범 방지)
            avail_w = max(160, self.view_w)
            avail_h = max(120, self.view_h)
            scale = min(avail_w / float(WIDTH), avail_h / float(HEIGHT))
            disp_w = max(160, int(WIDTH * scale))
            disp_h = max(120, int(HEIGHT * scale))
            off_x = max(0, (avail_w - disp_w) // 2)
            off_y = max(0, (avail_h - disp_h) // 2)
            disp = img.resize((disp_w, disp_h), Image.Resampling.BILINEAR)
            self.photo = ImageTk.PhotoImage(image=disp)
            if self.canvas_img_id is None:
                self.canvas_img_id = self.video_canvas.create_image(off_x, off_y, anchor=tk.NW, image=self.photo)
            else:
                self.video_canvas.coords(self.canvas_img_id, off_x, off_y)
                self.video_canvas.itemconfigure(self.canvas_img_id, image=self.photo)

        self.root.after(25, self._update_ui)

    def quit_app(self):
        if not self.running:
            return
        self.running = False
        self.audio_restart_event.set()
        if self._save_timer is not None:
            try:
                self.root.after_cancel(self._save_timer)
            except Exception:
                pass
        self._save_config()
        if getattr(self, "proc", None) is not None:
            try:
                self.proc.terminate()
            except Exception:
                pass
        self.root.destroy()


def main():
    faulthandler.enable()
    try:
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    except Exception:
        pass
    os.environ.setdefault("DISPLAY", ":0")
    os.environ.setdefault("XAUTHORITY", "/home/debian/.Xauthority")
    root = tk.Tk()
    ElevatorSafetyMonitor(root)
    root.mainloop()


if __name__ == "__main__":
    main()
