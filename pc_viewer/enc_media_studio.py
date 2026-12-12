#!/usr/bin/env python3
"""
암호화된 영상(.mjpeg.enc/.mp4.enc 등), 캡처 이미지(.jpg.enc/.png.enc),
음성(.wav.enc) 파일을 복호화하여 재생 및 보고 들을 수 있는 프로그램.
YYYYMMDD_HHMMSS_CONT 형식의 영상-음성 쌍을 짝지어 동기화 재생 지원.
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
import wave
from pathlib import Path
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from PIL import Image, ImageDraw

MAGIC = b"SL1680E1"
NONCE_LEN = 12
DEFAULT_KEY = Path.home() / "sl1680_enc_media.key"
DEFAULT_MEDIA_DIR = Path.home() / "enc_media"
TS_RE = re.compile(r"(\d{8}_\d{6})")


def load_key(key_path: Path) -> bytes:
    if not key_path.exists():
        raise FileNotFoundError(f"키 파일을 찾을 수 없습니다: {key_path}")
    key = key_path.read_bytes()
    if len(key) != 32:
        raise ValueError(f"AES-256 키 길이는 32바이트여야 합니다 (현재 {len(key)}바이트): {key_path}")
    return key


def extract_sync_ts(path: Path) -> str | None:
    m = TS_RE.search(path.name)
    return m.group(1) if m else None


def guess_aad_candidates(enc_path: Path) -> list[dict]:
    name = enc_path.name
    parts = set(enc_path.parts)
    is_cont = "_CONT" in name
    event_type = "CONTINUOUS" if is_cont else "EVENT"
    for ev in ("FALL", "SCREAM", "FIGHT", "HELP", "LOUD", "MANUAL"):
        if f"_{ev}_" in name or f"_{ev}." in name or name.startswith(f"{ev}_"):
            event_type = ev
            break

    lower = name.lower()
    if "audio" in parts or lower.endswith((".wav.enc", ".ogg.enc", ".mp3.enc")):
        fmt = "wav" if ".wav" in lower else "audio"
        base = {"kind": "audio_clip", "event": event_type, "format": fmt}
    elif lower.endswith((".mjpeg.enc", ".mp4.enc", ".avi.enc", ".mkv.enc", ".webm.enc")):
        fmt = lower.split(".")[-2]
        base = {"kind": "video_clip", "event": event_type, "format": fmt}
    else:
        fmt = "jpeg" if ".png" not in lower else "png"
        base = {"kind": "video_frame", "event": event_type, "format": fmt}

    candidates = [base]
    sync_ts = extract_sync_ts(enc_path)
    if sync_ts and is_cont:
        candidates.append({**base, "sync_ts": sync_ts})
    return candidates


def decrypt_file_bytes(enc_path: Path, key: bytes) -> bytes:
    blob = enc_path.read_bytes()
    min_len = len(MAGIC) + NONCE_LEN + 16
    if len(blob) < min_len or not blob.startswith(MAGIC):
        raise ValueError(f"암호화 헤더가 유효하지 않습니다: {enc_path}")
    nonce = blob[len(MAGIC):len(MAGIC) + NONCE_LEN]
    ct = blob[len(MAGIC) + NONCE_LEN:]

    raw_candidates: list[bytes | None] = []
    for meta in guess_aad_candidates(enc_path):
        raw_candidates.append(json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    raw_candidates.extend([b"{}", None])

    last_err = None
    for aad in raw_candidates:
        try:
            return AESGCM(key).decrypt(nonce, ct, aad)
        except Exception as exc:
            last_err = exc
    raise ValueError(f"복호화 실패 ({enc_path.name}): {last_err}")


def output_filename_for(enc_path: Path) -> str:
    if enc_path.name.endswith(".enc"):
        return enc_path.name[:-4]
    return f"{enc_path.name}.dec"


def unpack_mjpeg_frames(mjpeg_bytes: bytes, out_dir: Path, prefix: str) -> list[Path]:
    """길이 프리픽스(4B big-endian)로 저장된 MJPEG 스트림을 개별 .jpg 프레임으로 복원."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[Path] = []
    idx = 0
    pos = 0
    total = len(mjpeg_bytes)
    while pos + 4 <= total:
        flen = struct.unpack(">I", mjpeg_bytes[pos:pos + 4])[0]
        pos += 4
        if flen <= 0 or pos + flen > total:
            break
        fpath = out_dir / f"{prefix}_f{idx:05d}.jpg"
        fpath.write_bytes(mjpeg_bytes[pos:pos + flen])
        frames.append(fpath)
        pos += flen
        idx += 1
    return frames


def wav_duration_sec(wav_path: Path) -> float | None:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            fr = wf.getframerate()
            nf = wf.getnframes()
            if fr > 0 and nf > 0:
                return nf / float(fr)
    except Exception:
        pass
    return None


def decrypt_to_dir(enc_files: list[Path], key: bytes, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    restored = []
    for f in enc_files:
        plain = decrypt_file_bytes(f, key)
        dst = out_dir / output_filename_for(f)
        dst.write_bytes(plain)
        restored.append(dst)
    return restored


def build_contact_sheet(img_paths: list[Path], out_path: Path, cols: int = 3, thumb_w: int = 480, thumb_h: int = 360) -> Path:
    images = []
    for p in img_paths:
        try:
            im = Image.open(p).convert("RGB")
            im.thumbnail((thumb_w, thumb_h))
            canvas = Image.new("RGB", (thumb_w, thumb_h + 24), (24, 26, 30))
            x = (thumb_w - im.width) // 2
            y = (thumb_h - im.height) // 2
            canvas.paste(im, (x, y))
            draw = ImageDraw.Draw(canvas)
            draw.text((8, thumb_h + 4), p.name[:56], fill=(230, 237, 243))
            images.append(canvas)
        except Exception:
            continue
    if not images:
        raise ValueError("연락지(contact sheet)를 만들 이미지가 없습니다.")
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + 24)), (15, 17, 21))
    for idx, tile in enumerate(images):
        r, c = divmod(idx, cols)
        sheet.paste(tile, (c * thumb_w, r * (thumb_h + 24)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=90)
    return out_path


def launch_viewer(paths: list[Path], viewer: str | None = None, detach: bool = False):
    if not paths:
        return
    candidates = [viewer] if viewer else ["eog", "vlc", "xdg-open"]
    for cmd_name in candidates:
        if cmd_name and shutil.which(cmd_name):
            args = [cmd_name] + [str(p) for p in paths]
            if detach:
                subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            else:
                subprocess.run(args, check=False)
            return
    print("실행할 뷰어(eog/vlc/xdg-open)를 찾지 못했습니다. 복호화 파일 경로:")
    for p in paths:
        print(" ", p)


def start_audio_process(wav_path: Path, player: str | None = None) -> subprocess.Popen | None:
    candidates = [player] if player else ["paplay", "aplay", "vlc"]
    for cmd_name in candidates:
        if cmd_name and shutil.which(cmd_name):
            cmd = [cmd_name, "--play-and-exit", str(wav_path)] if cmd_name == "vlc" else [cmd_name, str(wav_path)]
            return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"재생기(paplay/aplay/vlc)를 찾지 못했습니다: {wav_path}")
    return None


def launch_audio_player(audio_paths: list[Path], player: str | None = None):
    for apath in audio_paths:
        print(f"[AUDIO] 재생: {apath.name}")
        proc = start_audio_process(apath, player=player)
        if proc is not None:
            proc.wait()


def launch_video_player(video_paths: list[Path], player: str | None = None):
    if not video_paths:
        return
    candidates = [player] if player else ["vlc", "xdg-open"]
    for cmd_name in candidates:
        if cmd_name and shutil.which(cmd_name):
            cmd = [cmd_name, "--play-and-exit"] + [str(p) for p in video_paths] if cmd_name == "vlc" else [cmd_name] + [str(p) for p in video_paths]
            subprocess.run(cmd, check=False)
            return
    print("동영상 재생기(vlc/xdg-open)를 찾지 못했습니다. 복호화 파일:")
    for p in video_paths:
        print(" ", p)


def play_synced_pairs(enc_files: list[Path], key: bytes, out_dir: Path, player: str | None = None, no_media: bool = False):
    """YYYYMMDD_HHMMSS 기준으로 영상 세그먼트와 음성 클립을 묶어 동기화 재생."""
    video_by_ts: dict[str, Path] = {}
    audio_by_ts: dict[str, Path] = {}

    for f in enc_files:
        ts = extract_sync_ts(f)
        if not ts:
            continue
        kind = guess_aad_candidates(f)[0].get("kind")
        if kind == "video_clip":
            video_by_ts[ts] = f
        elif kind == "audio_clip":
            audio_by_ts[ts] = f

    all_ts = sorted(set(video_by_ts.keys()) | set(audio_by_ts.keys()))
    if not all_ts:
        print("동기화 재생할 타임스탬프(YYYYMMDD_HHMMSS) 영상/음성 파일이 없습니다.")
        return

    for ts in all_ts:
        v_enc = video_by_ts.get(ts)
        a_enc = audio_by_ts.get(ts)
        print(f"\n[SYNC {ts}] video={v_enc.name if v_enc else '-'} | audio={a_enc.name if a_enc else '-'}")

        dec_wav: Path | None = None
        if a_enc is not None:
            wav_plain = decrypt_file_bytes(a_enc, key)
            dec_wav = out_dir / output_filename_for(a_enc)
            dec_wav.write_bytes(wav_plain)

        frames: list[Path] = []
        raw_video: Path | None = None
        if v_enc is not None:
            v_plain = decrypt_file_bytes(v_enc, key)
            dec_vid = out_dir / output_filename_for(v_enc)
            dec_vid.write_bytes(v_plain)
            if dec_vid.suffix.lower() == ".mjpeg":
                frames = unpack_mjpeg_frames(v_plain, out_dir / f"frames_{ts}", prefix=ts)
            else:
                raw_video = dec_vid

        if no_media:
            continue

        aud_proc = start_audio_process(dec_wav, player=player) if dec_wav else None
        try:
            if frames:
                dur = wav_duration_sec(dec_wav) if dec_wav else None
                step_sec = (dur / len(frames)) if (dur and dur > 0) else 0.1
                step_sec = max(0.02, min(step_sec, 1.0))
                t0 = time.monotonic()
                for idx, fp in enumerate(frames):
                    print(f"  [FRAME {idx + 1}/{len(frames)}] {fp.name}")
                    target_t = t0 + idx * step_sec
                    rem = target_t - time.monotonic()
                    if rem > 0:
                        time.sleep(rem)
            elif raw_video is not None:
                launch_video_player([raw_video], player=player)
            elif dec_wav is not None and aud_proc is not None:
                aud_proc.wait()
        finally:
            if aud_proc is not None and aud_proc.poll() is None:
                aud_proc.wait()


def collect_enc_files(target: Path, kind_filter: str | None = None) -> list[Path]:
    files = sorted(target.rglob("*.enc")) if target.is_dir() else [target]
    if not kind_filter or kind_filter in ("all", "synced"):
        return files
    out = []
    for f in files:
        kind = guess_aad_candidates(f)[0].get("kind", "")
        if kind_filter == "image" and kind == "video_frame":
            out.append(f)
        elif kind_filter == "video" and kind == "video_clip":
            out.append(f)
        elif kind_filter == "audio" and kind == "audio_clip":
            out.append(f)
    return out


def parse_args():
    p = argparse.ArgumentParser(description="암호화된 영상, 캡처 이미지, 음성 복호화 및 재생/보기 도구")
    p.add_argument("--key", type=Path, default=DEFAULT_KEY, help=f"32바이트 키 경로 (기본: {DEFAULT_KEY})")
    p.add_argument("--dir", type=Path, default=DEFAULT_MEDIA_DIR, help=f"암호화 미디어 폴더 또는 파일 (기본: {DEFAULT_MEDIA_DIR})")
    p.add_argument("--type", choices=["all", "image", "video", "audio", "synced"], default="all", help="대상 미디어 종류 필터")
    p.add_argument("--sync", action="store_true", help="YYYYMMDD_HHMMSS 기준으로 영상 세그먼트와 음성을 동기화 재생")
    p.add_argument("--list", action="store_true", help="암호화 파일 목록 및 추론 메타데이터 출력")
    p.add_argument("--decrypt-to", type=Path, help="복호화 결과를 저장할 폴더(지정 시 유지)")
    p.add_argument("--contact-sheet", type=Path, help="캡처 이미지들을 한 장의 그리드 이미지로 합성 저장")
    p.add_argument("--no-media", action="store_true", help="외부 재생기/뷰어 실행 생략(복호화/검증만 수행)")
    p.add_argument("--detach", action="store_true", help="GUI 뷰어/재생기를 백그라운드 창으로 띄움")
    p.add_argument("--viewer", type=str, help="이미지 뷰어 명령 지정 (예: eog, vlc, xdg-open)")
    p.add_argument("--player", type=str, help="음성/영상 재생기 명령 지정 (예: paplay, aplay, vlc)")
    return p.parse_args()


def main():
    args = parse_args()
    key = load_key(args.key)
    enc_files = collect_enc_files(args.dir, kind_filter=args.type)
    if not enc_files:
        print(f"대상 암호화 파일(.enc)이 없습니다: {args.dir} (type={args.type})")
        return 1

    if args.list:
        for f in enc_files:
            meta = guess_aad_candidates(f)[0]
            ts = extract_sync_ts(f) or "-"
            print(f"{f} | {f.stat().st_size}B | kind={meta['kind']} event={meta['event']} sync_ts={ts}")
        return 0

    tmp_ctx = tempfile.TemporaryDirectory(prefix="enc_media_studio_") if args.decrypt_to is None else None
    out_dir = args.decrypt_to if args.decrypt_to is not None else Path(tmp_ctx.name)

    try:
        if args.sync or args.type == "synced":
            play_synced_pairs(enc_files, key, out_dir, player=args.player, no_media=args.no_media)
            return 0

        restored = decrypt_to_dir(enc_files, key, out_dir)
        print(f"[OK] {len(restored)}개 파일 복호화 완료 -> {out_dir}")
        for r in restored:
            print(f"  - {r.name} ({r.stat().st_size} bytes)")

        imgs = [p for p in restored if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        auds = [p for p in restored if p.suffix.lower() in (".wav", ".ogg", ".mp3")]
        vids = [p for p in restored if p.suffix.lower() in (".mp4", ".avi", ".mkv", ".webm", ".mjpeg")]

        if args.contact_sheet and imgs:
            sheet_path = build_contact_sheet(imgs, args.contact_sheet)
            print(f"[SHEET] 연락지 생성 완료: {sheet_path}")
            if not args.no_media:
                launch_viewer([sheet_path], viewer=args.viewer, detach=args.detach)
                return 0

        if not args.no_media:
            if imgs:
                launch_viewer(imgs, viewer=args.viewer, detach=args.detach)
            if vids:
                launch_video_player(vids, player=args.player)
            if auds:
                launch_audio_player(auds, player=args.player)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
