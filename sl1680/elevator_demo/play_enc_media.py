#!/usr/bin/env python3
"""
billy@billylinux 머신에서 암호화된 영상(.jpg.enc) 및 음성(.wav.enc) 파일을
복호화하고 재생/보기 위한 클라이언트 스크립트.

사용 예:
  1) sl1680에서 키 파일과 enc_media를 가져온 뒤 실행:
     python3 play_enc_media.py --key /path/to/sl1680_enc_media.key --dir /path/to/enc_media
  2) 특정 음성 파일 복호화 후 재생:
     python3 play_enc_media.py --key sl1680_enc_media.key --play-audio /path/to/xxx.wav.enc
  3) 특정 날짜 영상 스냅샷들을 복호화 후 연속 재생(또는 ffplay/opencv/xdg-open):
     python3 play_enc_media.py --key sl1680_enc_media.key --play-video-dir /path/to/enc_media/video/20261212
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC = b"SL1680E1"
NONCE_LEN = 12


def decrypt_blob(blob: bytes, key: bytes, aad_obj: dict) -> bytes:
    min_len = len(MAGIC) + NONCE_LEN + 16
    if len(blob) < min_len or not blob.startswith(MAGIC):
        raise ValueError("Invalid encrypted file header")
    aad = json.dumps(aad_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    nonce = blob[len(MAGIC):len(MAGIC) + NONCE_LEN]
    ct = blob[len(MAGIC) + NONCE_LEN:]
    return AESGCM(key).decrypt(nonce, ct, aad)


def infer_meta_from_path(enc_path: Path) -> dict:
    parts = set(enc_path.parts)
    name = enc_path.name
    event_type = "EVENT"
    for ev in ("FALL", "SCREAM", "FIGHT", "HELP", "MANUAL"):
        if f"_{ev}_" in name or name.startswith(f"{ev}_"):
            event_type = ev
            break
    if "audio" in parts or name.endswith(".wav.enc"):
        return {"kind": "audio_clip", "event": event_type, "format": "wav"}
    return {"kind": "video_frame", "event": event_type, "format": "jpeg"}


def decrypt_to_temp(enc_path: Path, key: bytes, out_dir: Path) -> Path:
    meta = infer_meta_from_path(enc_path)
    plain = decrypt_blob(enc_path.read_bytes(), key, meta)
    clean_name = enc_path.name[:-4] if enc_path.name.endswith(".enc") else enc_path.name + ".dec"
    dst = out_dir / clean_name
    dst.write_bytes(plain)
    return dst


def play_audio_file(wav_path: Path):
    for cmd in (
        ["ffplay", "-nodisp", "-autoexit", str(wav_path)],
        ["paplay", str(wav_path)],
        ["aplay", str(wav_path)],
    ):
        if shutil.which(cmd[0]):
            subprocess.run(cmd, check=False)
            return
    print(f"재생기(ffplay/paplay/aplay)를 찾지 못했습니다. 복호화 파일: {wav_path}")


def play_video_sequence(video_dir: Path, key: bytes, fps: float = 4.0, out_dir: Path | None = None):
    enc_files = sorted(video_dir.rglob("*.jpg.enc"))
    if not enc_files:
        print(f"암호화 영상 프레임(.jpg.enc)이 없습니다: {video_dir}")
        return
    tmp_ctx = tempfile.TemporaryDirectory(prefix="sl1680_vid_") if out_dir is None else None
    target_dir = out_dir if out_dir is not None else Path(tmp_ctx.name)
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        dec_frames = [decrypt_to_temp(f, key, target_dir) for f in enc_files]
        if shutil.which("ffplay"):
            # 프레임 시퀀스를 1회 재생
            delay = max(0.05, 1.0 / max(0.5, fps))
            for frame in dec_frames:
                print(f"[FRAME] {frame}")
                subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(frame)], check=False)
                time.sleep(delay)
        else:
            delay = max(0.1, 1.0 / max(0.5, fps))
            for frame in dec_frames:
                print(f"[DECRYPTED] {frame}")
                time.sleep(delay)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def list_media(base_dir: Path):
    for p in sorted(base_dir.rglob("*.enc")):
        print(f"{p} ({p.stat().st_size} bytes)")


def main():
    ap = argparse.ArgumentParser(description="SL1680 암호화 영상/음성 복호화 및 재생 도구")
    ap.add_argument("--key", required=True, help="32-byte AES-256 키 파일 경로")
    ap.add_argument("--dir", help="암호화 저장 루트 디렉터리(/mnt/storage/storage/enc_media)")
    ap.add_argument("--list", action="store_true", help="암호화 파일 목록 출력")
    ap.add_argument("--play-audio", help="재생할 .wav.enc 파일 경로")
    ap.add_argument("--play-video-dir", help="재생할 .jpg.enc가 있는 디렉터리 경로")
    ap.add_argument("--fps", type=float, default=4.0, help="스냅샷 시퀀스 재생 속도(fps)")
    ap.add_argument("--decrypt-out", help="복호화 파일을 저장할 출력 폴더(지정 시 임시폴더 대신 저장)")
    args = ap.parse_args()

    key = Path(args.key).read_bytes()
    if len(key) != 32:
        raise SystemExit("키 파일은 정확히 32바이트여야 합니다.")

    if args.dir and args.list:
        list_media(Path(args.dir))
        return

    tmp_ctx = tempfile.TemporaryDirectory(prefix="sl1680_play_") if not args.decrypt_out else None
    out_dir = Path(args.decrypt_out) if args.decrypt_out else Path(tmp_ctx.name)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        if args.play_audio:
            dec_wav = decrypt_to_temp(Path(args.play_audio), key, out_dir)
            play_audio_file(dec_wav)
        elif args.play_video_dir:
            play_video_sequence(
                Path(args.play_video_dir),
                key,
                fps=args.fps,
                out_dir=Path(args.decrypt_out) if args.decrypt_out else None,
            )
        elif args.dir:
            list_media(Path(args.dir))
        else:
            ap.print_help()
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
