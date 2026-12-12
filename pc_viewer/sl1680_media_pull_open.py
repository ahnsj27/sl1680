#!/usr/bin/env python3
"""
billy@billylinux에서 sl1680의 미디어/암호화 파일을 복사하고,
영상(.mp4/.avi/.mkv/.mjpeg 등), JPEG 이미지(.jpg/.jpeg), WAV 음성(.wav)을
복호화하여 열거나 재생하는 통합 Python 프로그램.
"""
import argparse
import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC = b"SL1680E1"
NONCE_LEN = 12
TS_RE = re.compile(r"(\d{8}_\d{6})")


def pull_from_sl1680(host: str, user: str, remote_dir: str, local_dir: Path, port: int = 22, identity: str | None = None):
    local_dir.mkdir(parents=True, exist_ok=True)
    scp_cmd = ["scp", "-r", "-P", str(port)]
    if identity:
        scp_cmd.extend(["-i", identity])
    scp_cmd.extend([f"{user}@{host}:{remote_dir.rstrip('/')}", str(local_dir)])
    print(f"[PULL] 실행: {' '.join(scp_cmd)}")
    res = subprocess.run(scp_cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"sl1680 파일 복사 실패 (exit={res.returncode}). SSH 키 등록 또는 호스트/IP를 확인하세요.")
    print(f"[PULL] 완료 -> {local_dir}")


def load_key(key_path: Path | None) -> bytes | None:
    if key_path is None:
        return None
    if not key_path.exists():
        raise FileNotFoundError(f"키 파일을 찾을 수 없습니다: {key_path}")
    key = key_path.read_bytes()
    if len(key) != 32:
        raise ValueError(f"AES-256 키 길이는 32바이트여야 합니다 (현재 {len(key)}B): {key_path}")
    return key


def guess_aad_list(enc_path: Path) -> list[bytes | None]:
    name = enc_path.name
    parts = set(enc_path.parts)
    lower = name.lower()
    is_cont = "_CONT" in name
    event_type = "CONTINUOUS" if is_cont else "EVENT"
    for ev in ("FALL", "SCREAM", "FIGHT", "HELP", "LOUD", "MANUAL"):
        if f"_{ev}_" in name or f"_{ev}." in name or name.startswith(f"{ev}_"):
            event_type = ev
            break

    if "audio" in parts or lower.endswith((".wav.enc", ".ogg.enc", ".mp3.enc")):
        meta = {"kind": "audio_clip", "event": event_type, "format": "wav" if ".wav" in lower else "audio"}
    elif lower.endswith((".mjpeg.enc", ".mp4.enc", ".avi.enc", ".mkv.enc", ".webm.enc")):
        meta = {"kind": "video_clip", "event": event_type, "format": lower.split(".")[-2]}
    else:
        meta = {"kind": "video_frame", "event": event_type, "format": "jpeg" if ".png" not in lower else "png"}

    cands: list[bytes | None] = [json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")]
    m = TS_RE.search(name)
    if m and is_cont:
        cands.append(json.dumps({**meta, "sync_ts": m.group(1)}, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    cands.extend([b"{}", None])
    return cands


def open_or_decrypt_file(path: Path, key: bytes | None, out_dir: Path) -> Path:
    if path.suffix.lower() != ".enc":
        return path
    if key is None:
        raise ValueError(f"암호화 파일({path.name})을 열려면 --key 경로가 필요합니다.")
    blob = path.read_bytes()
    if len(blob) < len(MAGIC) + NONCE_LEN + 16 or not blob.startswith(MAGIC):
        raise ValueError(f"유효하지 않은 암호화 파일 헤더: {path}")
    nonce = blob[len(MAGIC):len(MAGIC) + NONCE_LEN]
    ct = blob[len(MAGIC) + NONCE_LEN:]
    gcm = AESGCM(key)
    last_err = None
    for aad in guess_aad_list(path):
        try:
            plain = gcm.decrypt(nonce, ct, aad)
            out_dir.mkdir(parents=True, exist_ok=True)
            dst = out_dir / path.name[:-4]
            dst.write_bytes(plain)
            return dst
        except Exception as exc:
            last_err = exc
    raise ValueError(f"복호화 실패 ({path.name}): {last_err}")


def unpack_mjpeg_if_needed(vid_path: Path, work_dir: Path) -> list[Path]:
    if vid_path.suffix.lower() != ".mjpeg":
        return [vid_path]
    data = vid_path.read_bytes()
    frames_dir = work_dir / f"frames_{vid_path.stem}"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frames: list[Path] = []
    pos = 0
    idx = 0
    while pos + 4 <= len(data):
        flen = struct.unpack(">I", data[pos:pos + 4])[0]
        pos += 4
        if flen <= 0 or pos + flen > len(data):
            break
        fp = frames_dir / f"{vid_path.stem}_{idx:05d}.jpg"
        fp.write_bytes(data[pos:pos + flen])
        frames.append(fp)
        pos += flen
        idx += 1
    return frames if frames else [vid_path]


def open_jpeg(img_path: Path, detach: bool = False):
    for cmd in ("eog", "xdg-open", "vlc"):
        if shutil.which(cmd):
            args = [cmd, str(img_path)]
            print(f"[IMAGE] 열기 ({cmd}): {img_path}")
            if detach:
                subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            else:
                subprocess.run(args, check=False)
            return
    print(f"[IMAGE] 뷰어를 찾지 못했습니다. 파일 경로: {img_path}")


def play_wav(wav_path: Path):
    for cmd in ("paplay", "aplay", "vlc"):
        if shutil.which(cmd):
            args = [cmd, "--play-and-exit", str(wav_path)] if cmd == "vlc" else [cmd, str(wav_path)]
            print(f"[AUDIO] 재생 ({cmd}): {wav_path}")
            subprocess.run(args, check=False)
            return
    print(f"[AUDIO] 재생기를 찾지 못했습니다. 파일 경로: {wav_path}")


def play_video(vid_path: Path, work_dir: Path, fps: float = 5.0):
    items = unpack_mjpeg_if_needed(vid_path, work_dir)
    if len(items) == 1 and items[0].suffix.lower() != ".jpg":
        for cmd in ("vlc", "xdg-open"):
            if shutil.which(cmd):
                args = [cmd, "--play-and-exit", str(items[0])] if cmd == "vlc" else [cmd, str(items[0])]
                print(f"[VIDEO] 재생 ({cmd}): {items[0]}")
                subprocess.run(args, check=False)
                return
        print(f"[VIDEO] 재생기를 찾지 못했습니다. 파일 경로: {items[0]}")
        return

    delay = max(0.05, 1.0 / max(0.5, fps))
    print(f"[VIDEO] MJPEG 프레임 {len(items)}장 순차 표시 (약 {fps} fps)")
    for fp in items:
        print(f"  - {fp.name}")
        time.sleep(delay)


def collect_media(target: Path, kind: str) -> list[Path]:
    exts_all = {".jpg", ".jpeg", ".wav", ".mp4", ".avi", ".mkv", ".webm", ".mjpeg", ".enc"}
    if target.is_file():
        return [target]
    found = [p for p in sorted(target.rglob("*")) if p.is_file() and p.suffix.lower() in exts_all]
    if kind == "all":
        return found
    out = []
    for p in found:
        low = p.name.lower()
        if kind == "image" and (".jpg" in low or ".jpeg" in low):
            out.append(p)
        elif kind == "audio" and ".wav" in low:
            out.append(p)
        elif kind == "video" and any(ext in low for ext in (".mp4", ".avi", ".mkv", ".webm", ".mjpeg")):
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser(description="sl1680 파일 복사 및 영상/JPEG/WAV 복호화 재생기")
    ap.add_argument("--pull", action="store_true", help="sl1680에서 먼저 파일 복사")
    ap.add_argument("--host", default="192.168.123.130", help="sl1680 IP 또는 호스트명")
    ap.add_argument("--user", default="debian", help="sl1680 SSH 사용자명")
    ap.add_argument("--port", type=int, default=22, help="sl1680 SSH 포트")
    ap.add_argument("--identity", help="SSH 개인키 경로 (선택)")
    ap.add_argument("--remote-dir", default="/mnt/storage/storage/enc_media", help="sl1680 원본 디렉터리")
    ap.add_argument("--local-dir", type=Path, default=Path("./enc_media"), help="billylinux 저장/조회 폴더")
    ap.add_argument("--key", type=Path, default=Path("./sl1680_enc_media.key"), help=".enc 복호화용 32B 키 파일")
    ap.add_argument("--open", dest="target_file", type=Path, help="특정 영상/JPEG/WAV(.enc 포함) 1개만 열어 재생")
    ap.add_argument("--type", choices=["all", "image", "audio", "video"], default="all", help="열기/재생할 미디어 종류")
    ap.add_argument("--out-dir", type=Path, help="복호화 파일을 남길 폴더(미지정 시 종료 후 임시폴더 자동 삭제)")
    ap.add_argument("--fps", type=float, default=5.0, help="MJPEG 프레임 시퀀스 표시 속도")
    ap.add_argument("--detach", action="store_true", help="이미지 뷰어를 백그라운드로 띄움")
    args = ap.parse_args()

    if args.pull:
        pull_from_sl1680(args.host, args.user, args.remote_dir, args.local_dir, port=args.port, identity=args.identity)

    key = load_key(args.key) if args.key and args.key.exists() else None
    tmp_ctx = tempfile.TemporaryDirectory(prefix="sl1680_open_") if args.out_dir is None else None
    work_dir = args.out_dir if args.out_dir is not None else Path(tmp_ctx.name)

    try:
        files = [args.target_file] if args.target_file else collect_media(args.local_dir, args.type)
        if not files:
            print(f"열거나 재생할 파일이 없습니다: {args.target_file or args.local_dir}")
            return 1

        for f in files:
            opened = open_or_decrypt_file(f, key, work_dir)
            low = opened.name.lower()
            if low.endswith((".jpg", ".jpeg")):
                open_jpeg(opened, detach=args.detach)
            elif low.endswith(".wav"):
                play_wav(opened)
            elif low.endswith((".mp4", ".avi", ".mkv", ".webm", ".mjpeg")):
                play_video(opened, work_dir, fps=args.fps)
            else:
                print(f"[FILE] 준비됨: {opened}")
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    sys.exit(main())
