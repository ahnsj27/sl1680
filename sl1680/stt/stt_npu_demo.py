#!/usr/bin/env python3
"""
Synaptics SL1680 실시간 USB Audio(AS33980) + VAD + SenseVoice Small STT 데모 (GUI Window)
"""
import argparse
import os
import queue
import sys
import threading
import time
import wave
import numpy as np
import tkinter as tk
from tkinter import scrolledtext

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from audio_vad import AlsaVadStreamer
from sensevoice_stt import SenseVoiceSTT


def save_wav(path: str, audio_f32: np.ndarray, sr: int = 16000):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        pcm16 = (np.clip(audio_f32, -1.0, 1.0) * 32767.0).astype(np.int16)
        wf.writeframes(pcm16.tobytes())


class SttWindow:
    def __init__(self, root: tk.Tk, args: argparse.Namespace):
        self.root = root
        self.args = args
        self.running = True
        self.listening = True
        self.vad = None
        self.vad_lock = threading.Lock()
        self.calibrated_threshold = args.threshold if args.threshold > 0 else None
        self.msg_queue: queue.Queue = queue.Queue()

        lang_label = args.lang if args.lang else "auto"
        self.root.title(f"SL1680 실시간 STT 데모 - SenseVoice Small ({lang_label})")
        self.root.geometry("760x580")
        self.root.minsize(660, 460)
        self.root.protocol("WM_DELETE_WINDOW", self.quit_app)
        self.root.bind("<Escape>", lambda _e: self.quit_app())

        header = tk.Label(
            root,
            text=f"SL1680 실시간 STT 데모 — SenseVoice Small (Language: {lang_label})",
            font=("Sans", 13, "bold"),
            pady=8,
        )
        header.pack(fill=tk.X, padx=12)

        self.status_label = tk.Label(
            root,
            text="초기화 중... SenseVoice Small 모델 로딩",
            font=("Sans", 10, "bold"),
            fg="#1f6feb",
            anchor="w",
        )
        self.status_label.pack(fill=tk.X, padx=12, pady=(0, 6))

        self.device_label = tk.Label(
            root,
            text=f"오디오 입력 장치: {args.device if args.device else '자동 감지 (XVF3800 우선)'}",
            font=("Sans", 9),
            fg="#57606a",
            anchor="w",
        )
        self.device_label.pack(fill=tk.X, padx=12, pady=(0, 6))

        btn_frame = tk.Frame(root)
        btn_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=12, pady=(0, 12))

        self.start_btn = tk.Button(
            btn_frame,
            text="인식 시작",
            command=self.start_recognition,
            bg="#2ea043",
            fg="white",
            activebackground="#238636",
            activeforeground="white",
            font=("Sans", 10, "bold"),
            padx=14,
            pady=6,
            state=tk.DISABLED,
        )
        self.start_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.stop_btn = tk.Button(
            btn_frame,
            text="인식 중지",
            command=self.stop_recognition,
            bg="#d29922",
            fg="white",
            activebackground="#bb8009",
            activeforeground="white",
            font=("Sans", 10, "bold"),
            padx=14,
            pady=6,
            state=tk.NORMAL,
        )
        self.stop_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.clear_btn = tk.Button(
            btn_frame,
            text="화면 지우기",
            command=self.clear_log,
            font=("Sans", 10),
            padx=12,
            pady=6,
        )
        self.clear_btn.pack(side=tk.LEFT)

        self.quit_btn = tk.Button(
            btn_frame,
            text="종료",
            command=self.quit_app,
            bg="#d9534f",
            fg="white",
            activebackground="#c9302c",
            activeforeground="white",
            font=("Sans", 10, "bold"),
            padx=18,
            pady=6,
        )
        self.quit_btn.pack(side=tk.RIGHT)

        vad_frame = tk.Frame(root)
        vad_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=12, pady=(0, 8))

        self.silence_var = tk.DoubleVar(value=args.silence_sec)
        self.min_speech_var = tk.DoubleVar(value=args.min_speech_sec)

        tk.Label(vad_frame, text="VAD 무음 종료(초):", font=("Sans", 10)).pack(side=tk.LEFT)
        self.silence_spin = tk.Spinbox(
            vad_frame,
            from_=0.2,
            to=5.0,
            increment=0.1,
            format="%.1f",
            textvariable=self.silence_var,
            command=self.apply_vad_timing,
            width=5,
            font=("Sans", 10),
        )
        self.silence_spin.pack(side=tk.LEFT, padx=(4, 14))
        self.silence_spin.bind("<Return>", lambda _e: self.apply_vad_timing())
        self.silence_spin.bind("<FocusOut>", lambda _e: self.apply_vad_timing())

        tk.Label(vad_frame, text="최소 발화(초):", font=("Sans", 10)).pack(side=tk.LEFT)
        self.min_speech_spin = tk.Spinbox(
            vad_frame,
            from_=0.2,
            to=3.0,
            increment=0.1,
            format="%.1f",
            textvariable=self.min_speech_var,
            command=self.apply_vad_timing,
            width=5,
            font=("Sans", 10),
        )
        self.min_speech_spin.pack(side=tk.LEFT, padx=(4, 10))
        self.min_speech_spin.bind("<Return>", lambda _e: self.apply_vad_timing())
        self.min_speech_spin.bind("<FocusOut>", lambda _e: self.apply_vad_timing())

        self.apply_vad_btn = tk.Button(
            vad_frame,
            text="적용",
            command=self.apply_vad_timing,
            font=("Sans", 9),
            padx=10,
            pady=2,
        )
        self.apply_vad_btn.pack(side=tk.LEFT)

        self.log_box = scrolledtext.ScrolledText(
            root,
            wrap=tk.WORD,
            height=14,
            font=("Sans", 11),
            state=tk.DISABLED,
            bg="#1e1e1e",
            fg="#f0f0f0",
            insertbackground="white",
            padx=10,
            pady=10,
        )
        self.log_box.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 8))
        self.log_box.tag_config("meta", foreground="#8b949e", font=("Sans", 9))
        self.log_box.tag_config("result", foreground="#7ee787", font=("Sans", 13, "bold"))
        self.log_box.tag_config("error", foreground="#ff7b72", font=("Sans", 10, "bold"))

        threading.Thread(target=self._stt_worker, daemon=True).start()
        self.root.after(100, self._poll_queue)

    def _get_vad_params(self) -> tuple[float, float]:
        try:
            sil = float(self.silence_var.get())
        except (ValueError, tk.TclError):
            sil = 0.8
        try:
            mins = float(self.min_speech_var.get())
        except (ValueError, tk.TclError):
            mins = 0.6
        sil = max(0.2, min(5.0, sil))
        mins = max(0.2, min(3.0, mins))
        return sil, mins

    def apply_vad_timing(self):
        sil, mins = self._get_vad_params()
        self.silence_var.set(round(sil, 1))
        self.min_speech_var.set(round(mins, 1))
        with self.vad_lock:
            if self.vad is not None:
                self.vad.silence_chunks_limit = max(1, int(sil * 1000 / 80))
                self.vad.min_speech_samples = int(self.vad.sample_rate * mins)
        self.msg_queue.put(("meta", f"[VAD] 시간 설정 적용: 무음 종료={sil:.1f}s, 최소 발화={mins:.1f}s\n"))

    def start_recognition(self):
        if not self.listening:
            self.listening = True
            self.start_btn.configure(state=tk.DISABLED)
            self.stop_btn.configure(state=tk.NORMAL)
            self.msg_queue.put(("status", "인식 재개 중...", "#1f6feb"))

    def stop_recognition(self):
        if self.listening:
            self.listening = False
            self.start_btn.configure(state=tk.NORMAL)
            self.stop_btn.configure(state=tk.DISABLED)
            self.msg_queue.put(("status", "인식 중지됨 — '인식 시작' 버튼을 누르세요.", "#d29922"))

    def clear_log(self):
        self.log_box.configure(state=tk.NORMAL)
        self.log_box.delete("1.0", tk.END)
        self.log_box.configure(state=tk.DISABLED)

    def _append_text(self, text: str, tag: str = "meta"):
        self.log_box.configure(state=tk.NORMAL)
        self.log_box.insert(tk.END, text, tag)
        self.log_box.see(tk.END)
        self.log_box.configure(state=tk.DISABLED)

    def _stt_worker(self):
        try:
            self.msg_queue.put(("status", "SenseVoice Small 모델 로딩 중...", "#1f6feb"))
            stt = SenseVoiceSTT(model_dir=self.args.model_dir, language=self.args.lang)

            count = 0
            while self.running:
                if not self.listening:
                    time.sleep(0.05)
                    continue

                sil, mins = self._get_vad_params()
                vad = AlsaVadStreamer(
                    sample_rate=16000,
                    chunk_ms=80,
                    silence_duration_sec=sil,
                    min_speech_sec=mins,
                    device=self.args.device,
                )
                with self.vad_lock:
                    self.vad = vad
                vad.start()
                self.msg_queue.put((
                    "device",
                    f"오디오 입력 장치: plughw:{vad.card_idx},0 ({vad.card_id})",
                ))

                try:
                    if self.calibrated_threshold is not None:
                        vad.rms_threshold = self.calibrated_threshold
                    else:
                        self.msg_queue.put(("status", "1초간 주변 배경 소음 측정 중...", "#d29922"))
                        th = vad.calibrate_noise_floor(duration_sec=1.0)
                        self.calibrated_threshold = th
                        self.msg_queue.put(("meta", f"[VAD] 자동 설정된 음성 감지 임계값: RMS >= {th:.1f}\n"))

                    self.msg_queue.put(("status", "대기 중 — 마이크에 대고 말씀하세요.", "#2ea043"))

                    for audio_f32 in vad.listen_utterances():
                        if not self.running or not self.listening:
                            break
                        count += 1
                        dur_sec = len(audio_f32) / 16000.0
                        wav_file = os.path.join(SCRIPT_DIR, "tmp", f"utterance_{count:03d}.wav")
                        save_wav(wav_file, audio_f32, 16000)

                        self.msg_queue.put(("status", f"음성 #{count} 인식 중...", "#d29922"))
                        res = stt.transcribe_audio(audio_f32, 16000)

                        if not self.running or not self.listening:
                            break

                        self.msg_queue.put((
                            "meta",
                            f"[STT #{count}] 발화: {dur_sec:.2f}s | 추론: {res['infer_ms']}ms\n",
                        ))
                        self.msg_queue.put(("result", f"  {res['text']}\n\n"))
                        self.msg_queue.put(("status", "대기 중 — 마이크에 대고 말씀하세요.", "#2ea043"))

                        if self.args.max_utterances > 0 and count >= self.args.max_utterances:
                            self.running = False
                            break
                finally:
                    with self.vad_lock:
                        self.vad = None
                    try:
                        vad.close()
                    except Exception:
                        pass

        except Exception as e:
            self.msg_queue.put(("status", f"오류 발생: {e}", "#cf222e"))
            self.msg_queue.put(("error", f"[ERROR] {e}\n"))

    def _poll_queue(self):
        if not self.running:
            return
        while True:
            try:
                kind, *payload = self.msg_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "status":
                msg, color = payload
                self.status_label.configure(text=msg, fg=color)
            elif kind == "device":
                self.device_label.configure(text=payload[0])
            elif kind in ("meta", "result", "error"):
                self._append_text(payload[0], kind)
        self.root.after(100, self._poll_queue)

    def quit_app(self):
        if not self.running:
            return
        self.running = False
        self.listening = False
        self.root.destroy()


def main():
    default_model = os.path.join(
        SCRIPT_DIR, "models", "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
    )
    parser = argparse.ArgumentParser(description="SL1680 SenseVoice Small 실시간 STT 데모")
    parser.add_argument("--model-dir", type=str, default=default_model, help="SenseVoice 모델 디렉터리 경로")
    parser.add_argument("--lang", type=str, default="ko", help="인식 언어 코드 (ko, en, ja, zh, yue, ''=자동)")
    parser.add_argument("--device", type=str, default=None, help="ALSA 캡처 장치 (예: plughw:2,0, None=XVF3800 우선 자동 선택)")
    parser.add_argument("--threshold", type=float, default=0.0, help="고정 VAD RMS 임계값 (0=자동 캘리브레이션)")
    parser.add_argument("--silence-sec", type=float, default=0.8, help="VAD 무음 종료 시간(초)")
    parser.add_argument("--min-speech-sec", type=float, default=0.6, help="VAD 최소 발화 시간(초)")
    parser.add_argument("--max-utterances", type=int, default=0, help="지정 횟수만큼 인식 후 종료 (0=무한 반복)")
    args = parser.parse_args()

    if "DISPLAY" not in os.environ:
        os.environ["DISPLAY"] = ":0"
    if "XAUTHORITY" not in os.environ:
        os.environ["XAUTHORITY"] = "/home/debian/.Xauthority"

    root = tk.Tk()
    SttWindow(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
