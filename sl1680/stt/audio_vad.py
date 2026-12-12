#!/usr/bin/env python3
"""
AS33980 USB Audio 실시간 캡처 및 VAD 모듈
- 블로킹 모드 + 80ms 청크 + 1.0s ALSA 링버퍼를 사용해 오디오 샘플 드롭(zero_ratio) 완전 제거
"""
import ctypes
import glob
import os
import time
import numpy as np

asound = ctypes.CDLL("libasound.so.2")

SND_PCM_STREAM_CAPTURE = 1
SND_PCM_FORMAT_S16_LE = 2
SND_PCM_ACCESS_RW_INTERLEAVED = 3


def find_usb_audio_card():
    usb_cards = []
    for card_dir in sorted(glob.glob("/proc/asound/card*")):
        if os.path.exists(os.path.join(card_dir, "usbid")):
            card_num = int(os.path.basename(card_dir).replace("card", ""))
            with open(os.path.join(card_dir, "id"), "r", encoding="utf-8") as f:
                card_id = f.read().strip()
            with open(os.path.join(card_dir, "usbid"), "r", encoding="utf-8") as f:
                usbid = f.read().strip().lower()
            usb_cards.append((card_num, card_id, usbid))

    if not usb_cards:
        return None, None

    # XMOS XVF3800 (VID 20b1 또는 id 'Processor') 우선 선택
    for card_num, card_id, usbid in usb_cards:
        if usbid.startswith("20b1:") or "processor" in card_id.lower() or "xvf3800" in card_id.lower():
            return card_num, card_id

    return usb_cards[0][0], usb_cards[0][1]


def set_capture_gain_optimal(card_idx: int, ratio: float = 0.90):
    handle = ctypes.c_void_p()
    if asound.snd_mixer_open(ctypes.byref(handle), 0) < 0:
        return
    asound.snd_mixer_attach.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    asound.snd_mixer_selem_register.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    asound.snd_mixer_load.argtypes = [ctypes.c_void_p]
    asound.snd_mixer_close.argtypes = [ctypes.c_void_p]
    asound.snd_mixer_first_elem.argtypes = [ctypes.c_void_p]
    asound.snd_mixer_first_elem.restype = ctypes.c_void_p
    asound.snd_mixer_elem_next.argtypes = [ctypes.c_void_p]
    asound.snd_mixer_elem_next.restype = ctypes.c_void_p
    asound.snd_mixer_selem_has_capture_switch.argtypes = [ctypes.c_void_p]
    asound.snd_mixer_selem_set_capture_switch_all.argtypes = [ctypes.c_void_p, ctypes.c_int]
    asound.snd_mixer_selem_has_capture_volume.argtypes = [ctypes.c_void_p]
    asound.snd_mixer_selem_get_capture_volume_range.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_long),
        ctypes.POINTER(ctypes.c_long),
    ]
    asound.snd_mixer_selem_set_capture_volume_all.argtypes = [ctypes.c_void_p, ctypes.c_long]

    if asound.snd_mixer_attach(handle, f"hw:{card_idx}".encode()) < 0:
        asound.snd_mixer_close(handle)
        return
    asound.snd_mixer_selem_register(handle, None, None)
    asound.snd_mixer_load(handle)
    elem = asound.snd_mixer_first_elem(handle)
    while elem:
        if asound.snd_mixer_selem_has_capture_switch(elem):
            asound.snd_mixer_selem_set_capture_switch_all(elem, 1)
        if asound.snd_mixer_selem_has_capture_volume(elem):
            vmin, vmax = ctypes.c_long(), ctypes.c_long()
            asound.snd_mixer_selem_get_capture_volume_range(elem, ctypes.byref(vmin), ctypes.byref(vmax))
            target_vol = int(vmin.value + (vmax.value - vmin.value) * ratio)
            asound.snd_mixer_selem_set_capture_volume_all(elem, target_vol)
        elem = asound.snd_mixer_elem_next(elem)
    asound.snd_mixer_close(handle)


class AlsaVadStreamer:
    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_ms: int = 80,
        rms_threshold: float = 650.0,
        silence_duration_sec: float = 0.9,
        min_speech_sec: float = 0.85,
        max_speech_sec: float = 15.0,
        pre_roll_sec: float = 0.4,
        device: str = None,
    ):
        if device and ":" in device:
            try:
                card_idx = int(device.split(":", 1)[1].split(",", 1)[0])
                id_path = f"/proc/asound/card{card_idx}/id"
                card_id = open(id_path, "r", encoding="utf-8").read().strip() if os.path.exists(id_path) else device
            except Exception:
                card_idx, card_id = find_usb_audio_card()
        else:
            card_idx, card_id = find_usb_audio_card()
        if card_idx is None:
            raise RuntimeError("USB Audio 장치를 찾을 수 없습니다. 연결 상태를 확인하세요.")

        self.card_idx = card_idx
        self.card_id = card_id
        self.sample_rate = sample_rate
        self.chunk_samples = int(sample_rate * chunk_ms / 1000)  # 1280 samples (80ms)
        self.rms_threshold = rms_threshold
        self.silence_chunks_limit = max(1, int(silence_duration_sec * 1000 / chunk_ms))
        self.min_speech_samples = int(sample_rate * min_speech_sec)
        self.max_speech_samples = int(sample_rate * max_speech_sec)
        self.pre_roll_chunks = max(1, int(pre_roll_sec * 1000 / chunk_ms))

        set_capture_gain_optimal(card_idx, ratio=0.90)

        self.pcm = ctypes.c_void_p()
        dev_str = (device if device else f"plughw:{card_idx},0").encode()
        # 블로킹 모드(0) + 1.0초 버퍼(1000000 us)로 오디오 샘플 유실 방지
        err = asound.snd_pcm_open(ctypes.byref(self.pcm), dev_str, SND_PCM_STREAM_CAPTURE, 0)
        if err < 0:
            raise RuntimeError(f"snd_pcm_open({dev_str.decode()}) 실패: {err}")

        err = asound.snd_pcm_set_params(
            self.pcm,
            SND_PCM_FORMAT_S16_LE,
            SND_PCM_ACCESS_RW_INTERLEAVED,
            1,
            sample_rate,
            1,
            1000000,
        )
        if err < 0:
            asound.snd_pcm_close(self.pcm)
            raise RuntimeError(f"snd_pcm_set_params 실패: {err}")

        self._buf = (ctypes.c_int16 * self.chunk_samples)()

    def start(self):
        asound.snd_pcm_prepare(self.pcm)

    def read_chunk(self) -> np.ndarray | None:
        ret = asound.snd_pcm_readi(self.pcm, self._buf, self.chunk_samples)
        if ret < 0:
            asound.snd_pcm_recover(self.pcm, ret, 1)
            return None
        return np.frombuffer(self._buf, dtype=np.int16)[:ret].copy()

    @staticmethod
    def _chunk_ac_rms(chunk: np.ndarray) -> float:
        x = chunk.astype(np.float32)
        x = x - float(np.mean(x))
        return float(np.sqrt(np.mean(x ** 2)))

    def calibrate_noise_floor(self, duration_sec: float = 1.0) -> float:
        # 초기 드라이버 안정화를 위해 첫 2청크 버림
        for _ in range(2):
            self.read_chunk()
        t0 = time.time()
        rms_list = []
        while time.time() - t0 < duration_sec:
            chunk = self.read_chunk()
            if chunk is not None:
                rms_list.append(self._chunk_ac_rms(chunk))
        if rms_list:
            noise_floor = float(np.percentile(rms_list, 50))
            self.rms_threshold = float(np.clip(noise_floor * 3.0, 550.0, 3500.0))
        return self.rms_threshold

    def listen_utterances(self):
        ring_buffer = []
        speech_buffer = []
        in_speech = False
        silence_count = 0
        voiced_chunks = 0
        collected_samples = 0

        while True:
            chunk = self.read_chunk()
            if chunk is None:
                continue

            rms = self._chunk_ac_rms(chunk)
            is_voiced = rms >= self.rms_threshold

            if not in_speech:
                ring_buffer.append(chunk)
                if len(ring_buffer) > self.pre_roll_chunks:
                    ring_buffer.pop(0)

                if is_voiced:
                    in_speech = True
                    silence_count = 0
                    voiced_chunks = 1
                    speech_buffer = list(ring_buffer)
                    collected_samples = sum(len(c) for c in speech_buffer)
                    ring_buffer.clear()
                    print(f"\n[VAD] 발화 시작 감지 (RMS={rms:.1f} >= {self.rms_threshold:.1f})", flush=True)
            else:
                speech_buffer.append(chunk)
                collected_samples += len(chunk)

                if is_voiced:
                    silence_count = 0
                    voiced_chunks += 1
                else:
                    silence_count += 1

                if silence_count >= self.silence_chunks_limit or collected_samples >= self.max_speech_samples:
                    in_speech = False
                    if collected_samples >= self.min_speech_samples and voiced_chunks >= 3:
                        pcm_i16 = np.concatenate(speech_buffer)
                        audio_f32 = pcm_i16.astype(np.float32) / 32768.0
                        yield audio_f32
                    else:
                        print(f"[VAD] 짧은 순간 잡음 무시 ({collected_samples / self.sample_rate:.2f}s)", flush=True)
                    speech_buffer.clear()
                    collected_samples = 0
                    silence_count = 0
                    voiced_chunks = 0

    def close(self):
        if self.pcm:
            asound.snd_pcm_close(self.pcm)
            self.pcm = None
