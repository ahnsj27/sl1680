"""
SL1680 경보 영상(스냅샷/프레임 시퀀스) 및 음성(WAV) AES-256-GCM 암호화 저장 모듈.
보드 부하를 최소화하기 위해 이벤트 발생 시점에만 호출되도록 설계.
"""
import io
import json
import os
import time
import wave
from pathlib import Path
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC = b"SL1680E1"
NONCE_LEN = 12
DEFAULT_ENC_DIR = "/mnt/storage/storage/enc_media"
DEFAULT_KEY_PATH = "/home/debian/.config/sl1680_enc_media.key"


def load_or_create_key(key_path: str | Path = DEFAULT_KEY_PATH) -> bytes:
    p = Path(key_path)
    if p.exists():
        key = p.read_bytes()
        if len(key) != 32:
            raise ValueError(f"AES-256 키 길이가 32바이트가 아닙니다: {len(key)}")
        return key
    p.parent.mkdir(parents=True, exist_ok=True)
    key = AESGCM.generate_key(bit_length=256)
    p.write_bytes(key)
    os.chmod(p, 0o600)
    return key


def pcm_i16_to_wav_bytes(pcm_i16: bytes, sample_rate: int = 16000, channels: int = 1, sampwidth: int = 2) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_i16)
    return buf.getvalue()


class EncryptedMediaVault:
    def __init__(self, base_dir: str | Path = DEFAULT_ENC_DIR, key_path: str | Path = DEFAULT_KEY_PATH):
        self.base_dir = Path(base_dir)
        self.key_path = Path(key_path)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._aesgcm = AESGCM(load_or_create_key(self.key_path))

    def _out_path(self, kind: str, filename: str, ts: float | None = None) -> Path:
        tm = time.localtime(ts if ts is not None else time.time())
        day_dir = self.base_dir / kind / time.strftime("%Y%m%d", tm)
        day_dir.mkdir(parents=True, exist_ok=True)
        name = Path(filename).name
        if not name.endswith(".enc"):
            name = f"{name}.enc"
        return day_dir / name

    def encrypt_payload(self, plain: bytes, aad_obj: dict | None = None) -> bytes:
        aad = json.dumps(aad_obj or {}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        nonce = os.urandom(NONCE_LEN)
        ct = self._aesgcm.encrypt(nonce, plain, aad)
        return MAGIC + nonce + ct

    def decrypt_payload(self, blob: bytes, aad_obj: dict | None = None) -> bytes:
        min_len = len(MAGIC) + NONCE_LEN + 16
        if len(blob) < min_len or not blob.startswith(MAGIC):
            raise ValueError("유효하지 않거나 손상된 암호화 데이터입니다.")
        aad = json.dumps(aad_obj or {}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        nonce = blob[len(MAGIC):len(MAGIC) + NONCE_LEN]
        ct = blob[len(MAGIC) + NONCE_LEN:]
        return self._aesgcm.decrypt(nonce, ct, aad)

    def save_jpeg_bytes(self, jpeg_bytes: bytes, filename: str, event_type: str = "EVENT", ts: float | None = None) -> Path:
        meta = {"kind": "video_frame", "event": event_type, "format": "jpeg"}
        out = self._out_path("video", filename, ts=ts)
        out.write_bytes(self.encrypt_payload(jpeg_bytes, meta))
        return out

    def save_mp4_bytes(self, mp4_bytes: bytes, filename: str, event_type: str = "EVENT", ts: float | None = None) -> Path:
        meta = {"kind": "video_clip", "event": event_type, "format": "mp4"}
        out = self._out_path("video", filename, ts=ts)
        out.write_bytes(self.encrypt_payload(mp4_bytes, meta))
        return out

    def save_wav_bytes(self, wav_bytes: bytes, filename: str, event_type: str = "EVENT", ts: float | None = None) -> Path:
        meta = {"kind": "audio_clip", "event": event_type, "format": "wav"}
        out = self._out_path("audio", filename, ts=ts)
        out.write_bytes(self.encrypt_payload(wav_bytes, meta))
        return out

    def save_pcm_clip(self, pcm_i16: bytes, filename: str, event_type: str = "EVENT", sample_rate: int = 16000, ts: float | None = None) -> Path:
        wav_bytes = pcm_i16_to_wav_bytes(pcm_i16, sample_rate=sample_rate, channels=1, sampwidth=2)
        return self.save_wav_bytes(wav_bytes, filename, event_type=event_type, ts=ts)
