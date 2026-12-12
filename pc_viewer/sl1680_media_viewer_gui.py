#!/usr/bin/env python3
"""
billy@billylinux GTK 3 미디어 뷰어·재생기.
- 'Load Key' 버튼으로 sl1680_enc_media.key(32바이트 AES-256) 로딩
- 'Open Media' 버튼으로 영상/이미지/오디오(.enc 포함) 선택 및 하나씩 순차 보기/듣기
"""
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

import gi
gi.require_version("Gtk", "3.0")
gi.require_version("GdkPixbuf", "2.0")
from gi.repository import GdkPixbuf, GLib, Gtk

MAGIC = b"SL1680E1"
NONCE_LEN = 12
TS_RE = re.compile(r"(\d{8}_\d{6})")
DEFAULT_DIR = Path("/media/billy/e628e9fa-ed4f-42e4-a089-0cf905cd90d2/work/synaptics/test")
DEFAULT_KEY = DEFAULT_DIR / "sl1680_enc_media.key"
DEFAULT_REMOTE_IP = "192.168.123.130"
DEFAULT_REMOTE_USER = "debian"
DEFAULT_REMOTE_MEDIA_DIR = "/mnt/storage/storage/enc_media"
DEFAULT_REMOTE_KEY_PATH = "/home/debian/.config/sl1680_enc_media.key"


def load_key_bytes(key_path: Path) -> bytes:
    if not key_path.exists():
        raise FileNotFoundError(f"키 파일을 찾을 수 없습니다: {key_path}")
    data = key_path.read_bytes()
    if len(data) != 32:
        raise ValueError(f"AES-256 키 길이는 32바이트여야 합니다 (현재 {len(data)}바이트): {key_path}")
    return data


def guess_aad_candidates(enc_path: Path) -> list[bytes | None]:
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
        fmt = "png" if ".png" in lower else "jpeg"
        meta = {"kind": "video_frame", "event": event_type, "format": fmt}

    cands: list[bytes | None] = [
        json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ]
    m = TS_RE.search(name)
    if m and is_cont:
        cands.append(
            json.dumps({**meta, "sync_ts": m.group(1)}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        )
    cands.extend([b"{}", None])
    return cands


def decrypt_media_file(enc_path: Path, key_bytes: bytes | None, out_dir: Path) -> Path:
    if enc_path.suffix.lower() != ".enc":
        return enc_path
    if key_bytes is None:
        raise ValueError("먼저 'Load Key' 버튼으로 sl1680_enc_media.key를 로딩하세요.")

    blob = enc_path.read_bytes()
    if len(blob) < len(MAGIC) + NONCE_LEN + 16 or not blob.startswith(MAGIC):
        raise ValueError(f"유효하지 않은 암호화 헤더: {enc_path.name}")

    nonce = blob[len(MAGIC):len(MAGIC) + NONCE_LEN]
    ct = blob[len(MAGIC) + NONCE_LEN:]
    gcm = AESGCM(key_bytes)
    last_err = None
    for aad in guess_aad_candidates(enc_path):
        try:
            plain = gcm.decrypt(nonce, ct, aad)
            out_dir.mkdir(parents=True, exist_ok=True)
            dst = out_dir / enc_path.name[:-4]
            dst.write_bytes(plain)
            return dst
        except Exception as exc:
            last_err = exc
    raise ValueError(f"복호화 실패 ({enc_path.name}): {last_err}")


def classify_opened_file(path: Path) -> str:
    low = path.name.lower()
    if low.endswith((".jpg", ".jpeg", ".png")):
        return "image"
    if low.endswith((".wav", ".mp3", ".ogg")):
        return "audio"
    if low.endswith((".mp4", ".avi", ".mkv", ".webm", ".mjpeg")):
        return "video"
    return "other"


class MediaViewerWindow(Gtk.Window):
    def __init__(self):
        super().__init__(title="SL1680 암호화 미디어 뷰어 & 플레이어")
        self.set_default_size(920, 640)
        self.set_position(Gtk.WindowPosition.CENTER)

        self.key_bytes: bytes | None = None
        self.key_path: Path | None = None
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="sl1680_gui_"))
        self.media_queue: list[Path] = []
        self.cur_idx: int = -1
        self.audio_proc: subprocess.Popen | None = None
        self.mjpeg_frames: list[Path] = []
        self.mjpeg_timer_id: int | None = None

        self._build_ui()

        if DEFAULT_KEY.exists():
            try:
                self._apply_key(DEFAULT_KEY)
            except Exception as exc:
                self._set_status(f"기본 키 자동 로딩 실패: {exc}")

    def _build_ui(self):
        vbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        vbox.set_margin_top(10)
        vbox.set_margin_bottom(10)
        vbox.set_margin_start(10)
        vbox.set_margin_end(10)
        self.add(vbox)

        # 상단 툴바: Load Key, Open Media, Prev, Next, Stop Audio
        toolbar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        vbox.pack_start(toolbar, False, False, 0)

        btn_key = Gtk.Button(label="Load Key")
        btn_key.connect("clicked", self.on_load_key_clicked)
        toolbar.pack_start(btn_key, False, False, 0)

        btn_open = Gtk.Button(label="Open Media")
        btn_open.connect("clicked", self.on_open_media_clicked)
        toolbar.pack_start(btn_open, False, False, 0)

        self.btn_prev = Gtk.Button(label="◀ 이전 파일")
        self.btn_prev.connect("clicked", self.on_prev_clicked)
        self.btn_prev.set_sensitive(False)
        toolbar.pack_start(self.btn_prev, False, False, 0)

        self.btn_next = Gtk.Button(label="다음 파일 ▶")
        self.btn_next.connect("clicked", self.on_next_clicked)
        self.btn_next.set_sensitive(False)
        toolbar.pack_start(self.btn_next, False, False, 0)

        btn_stop_aud = Gtk.Button(label="■ 음성 정지")
        btn_stop_aud.connect("clicked", lambda _b: self._stop_audio())
        toolbar.pack_start(btn_stop_aud, False, False, 0)

        self.lbl_key = Gtk.Label(label="Key: 미로딩")
        self.lbl_key.set_xalign(0.0)
        toolbar.pack_start(self.lbl_key, True, True, 8)

        # 타겟 보드(SL1680) 접속 및 미디어 복사 바
        sync_bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        vbox.pack_start(sync_bar, False, False, 0)

        sync_bar.pack_start(Gtk.Label(label="Target IP:"), False, False, 0)
        self.entry_ip = Gtk.Entry()
        self.entry_ip.set_text(DEFAULT_REMOTE_IP)
        self.entry_ip.set_width_chars(15)
        sync_bar.pack_start(self.entry_ip, False, False, 0)

        sync_bar.pack_start(Gtk.Label(label="ID:"), False, False, 0)
        self.entry_user = Gtk.Entry()
        self.entry_user.set_text(DEFAULT_REMOTE_USER)
        self.entry_user.set_width_chars(10)
        sync_bar.pack_start(self.entry_user, False, False, 0)

        sync_bar.pack_start(Gtk.Label(label="PW:"), False, False, 0)
        self.entry_pw = Gtk.Entry()
        self.entry_pw.set_visibility(False)
        self.entry_pw.set_placeholder_text("비밀번호 (키 접속 시 생략)")
        self.entry_pw.set_width_chars(16)
        sync_bar.pack_start(self.entry_pw, False, False, 0)

        self.btn_pull = Gtk.Button(label="보드에서 복사 (Pull)")
        self.btn_pull.connect("clicked", self.on_pull_media_clicked)
        sync_bar.pack_start(self.btn_pull, False, False, 0)

        # 중앙 분할: 좌측 파일 목록(하나씩 선택 가능), 우측 미리보기/상태 영역
        paned = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL)
        vbox.pack_start(paned, True, True, 0)

        left_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        left_box.set_size_request(320, -1)
        left_lbl = Gtk.Label(label="불러온 미디어 목록 (클릭하여 하나씩 열기)")
        left_lbl.set_xalign(0.0)
        left_box.pack_start(left_lbl, False, False, 0)

        self.list_store = Gtk.ListStore(int, str, str)
        self.tree = Gtk.TreeView(model=self.list_store)
        self.tree.append_column(Gtk.TreeViewColumn("#", Gtk.CellRendererText(), text=0))
        self.tree.append_column(Gtk.TreeViewColumn("파일명", Gtk.CellRendererText(), text=1))
        self.tree.connect("row-activated", self.on_row_activated)

        list_scroll = Gtk.ScrolledWindow()
        list_scroll.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
        list_scroll.add(self.tree)
        left_box.pack_start(list_scroll, True, True, 0)
        paned.pack1(left_box, False, False)

        right_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self.lbl_current = Gtk.Label(label="선택된 파일: 없음")
        self.lbl_current.set_xalign(0.0)
        right_box.pack_start(self.lbl_current, False, False, 0)

        img_scroll = Gtk.ScrolledWindow()
        img_scroll.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
        self.img_widget = Gtk.Image()
        img_scroll.add(self.img_widget)
        right_box.pack_start(img_scroll, True, True, 0)

        self.txt_info = Gtk.Label(label="Load Key로 sl1680_enc_media.key를 로딩한 뒤 Open Media로 파일을 선택하세요.")
        self.txt_info.set_line_wrap(True)
        self.txt_info.set_xalign(0.0)
        right_box.pack_start(self.txt_info, False, False, 0)
        paned.pack2(right_box, True, False)

        # 하단 상태바
        self.status_lbl = Gtk.Label(label="준비됨")
        self.status_lbl.set_xalign(0.0)
        vbox.pack_start(self.status_lbl, False, False, 0)

        self.connect("destroy", self.on_destroy)

    def _set_status(self, msg: str):
        self.status_lbl.set_text(msg)

    def _apply_key(self, path: Path):
        key = load_key_bytes(path)
        self.key_bytes = key
        self.key_path = path
        self.lbl_key.set_text(f"Key: {path.name} (32B OK)")
        self._set_status(f"키 로딩 완료: {path}")

    def on_load_key_clicked(self, _btn):
        dialog = Gtk.FileChooserDialog(
            title="sl1680_enc_media.key 선택",
            parent=self,
            action=Gtk.FileChooserAction.OPEN,
        )
        dialog.add_buttons(
            Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL,
            Gtk.STOCK_OPEN, Gtk.ResponseType.OK,
        )
        start_dir = str(DEFAULT_DIR if DEFAULT_DIR.exists() else Path.home())
        dialog.set_current_folder(start_dir)

        resp = dialog.run()
        fname = dialog.get_filename()
        dialog.destroy()
        if resp == Gtk.ResponseType.OK and fname:
            try:
                self._apply_key(Path(fname))
            except Exception as exc:
                self._show_error(str(exc))

    def on_open_media_clicked(self, _btn):
        dialog = Gtk.FileChooserDialog(
            title="미디어 파일 선택 (.enc / .jpg / .wav / .mp4 / .mjpeg)",
            parent=self,
            action=Gtk.FileChooserAction.OPEN,
        )
        dialog.set_select_multiple(True)
        dialog.add_buttons(
            Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL,
            Gtk.STOCK_OPEN, Gtk.ResponseType.OK,
        )
        media_dir = DEFAULT_DIR / "enc_media"
        dialog.set_current_folder(str(media_dir if media_dir.exists() else DEFAULT_DIR))

        resp = dialog.run()
        filenames = dialog.get_filenames()
        dialog.destroy()
        if resp == Gtk.ResponseType.OK and filenames:
            self.media_queue = [Path(p) for p in sorted(filenames)]
            self.list_store.clear()
            for idx, p in enumerate(self.media_queue, start=1):
                self.list_store.append([idx, p.name, str(p)])
            self.cur_idx = 0
            self._update_nav_buttons()
            self._open_index(self.cur_idx)

    def on_pull_media_clicked(self, _btn):
        host = self.entry_ip.get_text().strip()
        user = self.entry_user.get_text().strip()
        pw = self.entry_pw.get_text()
        if not host or not user:
            self._show_error("Target IP와 ID를 입력하세요.")
            return
        if pw and not shutil.which("sshpass"):
            self._show_error("비밀번호 접속을 위해 sshpass 패키지가 필요합니다. (sudo apt install sshpass)")
            return

        local_dir = DEFAULT_DIR / "enc_media"
        local_dir.mkdir(parents=True, exist_ok=True)
        self.btn_pull.set_sensitive(False)
        self.btn_pull.set_label("복사 중...")
        self._set_status(f"{user}@{host}:{DEFAULT_REMOTE_MEDIA_DIR} 복사 중...")

        def _worker():
            env = os.environ.copy()
            ssh_prefix = ["sshpass", "-e", "ssh"] if pw else ["ssh"]
            if pw:
                env["SSHPASS"] = pw
            ssh_opts = ["-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=8"]
            if not pw:
                ssh_opts.extend(["-o", "BatchMode=yes"])

            try:
                remote_cmd = (
                    f"tar --warning=no-file-changed -C {shlex.quote(DEFAULT_REMOTE_MEDIA_DIR)} -cf - . "
                    "|| [ $? -eq 1 ]"
                )
                ssh_proc = subprocess.Popen(
                    [*ssh_prefix, *ssh_opts, f"{user}@{host}", remote_cmd],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                )
                tar_proc = subprocess.Popen(
                    ["tar", "-C", str(local_dir), "-xf", "-"],
                    stdin=ssh_proc.stdout,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                if ssh_proc.stdout is not None:
                    ssh_proc.stdout.close()
                _, tar_err = tar_proc.communicate()
                _, ssh_err = ssh_proc.communicate()

                if ssh_proc.returncode not in (0, 1) or tar_proc.returncode != 0:
                    err_msg = (ssh_err.decode(errors="ignore") or tar_err.decode(errors="ignore")).strip()
                    raise RuntimeError(err_msg or f"SSH/TAR 오류 (ssh={ssh_proc.returncode}, tar={tar_proc.returncode})")

                # 로컬 키 파일이 없으면 보드에서 함께 복사
                if not DEFAULT_KEY.exists():
                    scp_prefix = ["sshpass", "-e", "scp"] if pw else ["scp"]
                    scp_res = subprocess.run(
                        [*scp_prefix, *ssh_opts, f"{user}@{host}:{DEFAULT_REMOTE_KEY_PATH}", str(DEFAULT_KEY)],
                        capture_output=True,
                        text=True,
                        env=env,
                    )
                    if scp_res.returncode == 0 and DEFAULT_KEY.exists():
                        os.chmod(DEFAULT_KEY, 0o600)

                enc_files = sorted(local_dir.rglob("*.enc"), key=lambda p: p.stat().st_mtime, reverse=True)
                GLib.idle_add(self._on_pull_finished, enc_files, None)
            except Exception as exc:
                GLib.idle_add(self._on_pull_finished, [], str(exc))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_pull_finished(self, enc_files: list[Path], error: str | None):
        self.btn_pull.set_sensitive(True)
        self.btn_pull.set_label("보드에서 복사 (Pull)")
        if error:
            self._show_error(f"복사 실패: {error}")
            return False

        if self.key_bytes is None and DEFAULT_KEY.exists():
            try:
                self._apply_key(DEFAULT_KEY)
            except Exception:
                pass

        self.media_queue = enc_files
        self.list_store.clear()
        for idx, p in enumerate(self.media_queue, start=1):
            self.list_store.append([idx, p.name, str(p)])
        self._set_status(f"복사 완료: {len(self.media_queue)}개 파일 (최신순)")
        if self.media_queue:
            self.cur_idx = 0
            self._update_nav_buttons()
            self._open_index(0)
        return False

    def on_row_activated(self, _tree, path, _col):
        model_iter = self.list_store.get_iter(path)
        idx_1based = self.list_store.get_value(model_iter, 0)
        self.cur_idx = idx_1based - 1
        self._update_nav_buttons()
        self._open_index(self.cur_idx)

    def on_prev_clicked(self, _btn):
        if self.cur_idx > 0:
            self.cur_idx -= 1
            self._update_nav_buttons()
            self._open_index(self.cur_idx)

    def on_next_clicked(self, _btn):
        if self.cur_idx + 1 < len(self.media_queue):
            self.cur_idx += 1
            self._update_nav_buttons()
            self._open_index(self.cur_idx)

    def _update_nav_buttons(self):
        self.btn_prev.set_sensitive(self.cur_idx > 0)
        self.btn_next.set_sensitive(0 <= self.cur_idx + 1 < len(self.media_queue))

    def _stop_audio(self):
        if self.audio_proc is not None and self.audio_proc.poll() is None:
            try:
                self.audio_proc.terminate()
            except Exception:
                pass
        self.audio_proc = None

    def _stop_mjpeg_timer(self):
        if self.mjpeg_timer_id is not None:
            GLib.source_remove(self.mjpeg_timer_id)
            self.mjpeg_timer_id = None
        self.mjpeg_frames = []

    def _display_pixbuf(self, img_path: Path):
        pixbuf = GdkPixbuf.Pixbuf.new_from_file(str(img_path))
        max_w, max_h = 560, 440
        w, h = pixbuf.get_width(), pixbuf.get_height()
        scale = min(max_w / max(1, w), max_h / max(1, h), 1.0)
        if scale < 1.0:
            pixbuf = pixbuf.scale_simple(max(1, int(w * scale)), max(1, int(h * scale)), GdkPixbuf.InterpType.BILINEAR)
        self.img_widget.set_from_pixbuf(pixbuf)

    def _open_index(self, idx: int):
        if idx < 0 or idx >= len(self.media_queue):
            return
        self._stop_audio()
        self._stop_mjpeg_timer()

        src = self.media_queue[idx]
        self.lbl_current.set_text(f"선택된 파일 [{idx + 1}/{len(self.media_queue)}]: {src.name}")
        try:
            opened = decrypt_media_file(src, self.key_bytes, self.tmp_dir)
            kind = classify_opened_file(opened)
            self.txt_info.set_text(f"복호화/준비 완료: {opened} ({opened.stat().st_size} bytes, 유형={kind})")

            if kind == "image":
                self._display_pixbuf(opened)
                self._set_status(f"이미지 표시 중: {opened.name}")
            elif kind == "audio":
                self.img_widget.clear()
                self._play_audio_file(opened)
                self._set_status(f"오디오 재생 중: {opened.name}")
            elif kind == "video":
                self._play_video_file(opened)
                self._set_status(f"영상 재생 처리 완료: {opened.name}")
            else:
                self.img_widget.clear()
                self._set_status(f"파일 준비됨: {opened.name}")
        except Exception as exc:
            self._show_error(str(exc))

    def _play_audio_file(self, wav_path: Path):
        for cmd in ("paplay", "aplay", "vlc"):
            if shutil.which(cmd):
                args = [cmd, "--play-and-exit", str(wav_path)] if cmd == "vlc" else [cmd, str(wav_path)]
                self.audio_proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.txt_info.set_text(f"오디오 재생기({cmd}) 실행: {wav_path.name}")
                return
        self.txt_info.set_text(f"오디오 재생기(paplay/aplay/vlc)를 찾지 못했습니다: {wav_path}")

    def _play_video_file(self, vid_path: Path):
        if vid_path.suffix.lower() == ".mjpeg":
            raw = vid_path.read_bytes()
            fdir = self.tmp_dir / f"mjpeg_{vid_path.stem}"
            fdir.mkdir(parents=True, exist_ok=True)
            frames: list[Path] = []
            pos, i = 0, 0
            while pos + 4 <= len(raw):
                flen = struct.unpack(">I", raw[pos:pos + 4])[0]
                pos += 4
                if flen <= 0 or pos + flen > len(raw):
                    break
                fp = fdir / f"{vid_path.stem}_{i:05d}.jpg"
                fp.write_bytes(raw[pos:pos + flen])
                frames.append(fp)
                pos += flen
                i += 1
            if frames:
                self.mjpeg_frames = frames
                self._mjpeg_pos = 0
                self._display_pixbuf(self.mjpeg_frames[0])
                self.mjpeg_timer_id = GLib.timeout_add(150, self._step_mjpeg_frame)
                self.txt_info.set_text(f"MJPEG {len(frames)}프레임 미리보기 재생 중 ({vid_path.name})")
                return

        for cmd in ("vlc", "xdg-open"):
            if shutil.which(cmd):
                args = [cmd, "--play-and-exit", str(vid_path)] if cmd == "vlc" else [cmd, str(vid_path)]
                subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.txt_info.set_text(f"동영상 재생기({cmd}) 실행: {vid_path.name}")
                return
        self.txt_info.set_text(f"동영상 재생기를 찾지 못했습니다: {vid_path}")

    def _step_mjpeg_frame(self) -> bool:
        self._mjpeg_pos += 1
        if self._mjpeg_pos >= len(self.mjpeg_frames):
            self.mjpeg_timer_id = None
            return False
        self._display_pixbuf(self.mjpeg_frames[self._mjpeg_pos])
        return True

    def _show_error(self, message: str):
        self._set_status(f"오류: {message}")
        dlg = Gtk.MessageDialog(
            transient_for=self,
            flags=0,
            message_type=Gtk.MessageType.ERROR,
            buttons=Gtk.ButtonsType.OK,
            text=message,
        )
        dlg.run()
        dlg.destroy()

    def on_destroy(self, _win):
        self._stop_audio()
        self._stop_mjpeg_timer()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        Gtk.main_quit()


def main():
    win = MediaViewerWindow()
    win.show_all()
    Gtk.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
