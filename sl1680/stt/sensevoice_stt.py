#!/usr/bin/env python3
"""
SenseVoice Small (sherpa-onnx INT8) STT Wrapper for SL1680
"""
import os
import time
import numpy as np
import sherpa_onnx


class SenseVoiceSTT:
    def __init__(
        self,
        model_dir: str = "/home/debian/nfs/stt/models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
        language: str = "ko",
        num_threads: int = 4,
        use_itn: bool = True,
    ):
        model_path = os.path.join(model_dir, "model.int8.onnx")
        tokens_path = os.path.join(model_dir, "tokens.txt")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"SenseVoice 모델 파일이 없습니다: {model_path}")
        if not os.path.exists(tokens_path):
            raise FileNotFoundError(f"SenseVoice tokens 파일이 없습니다: {tokens_path}")

        t0 = time.perf_counter()
        print(f"[SenseVoice] 모델 로딩 중... ({model_path})", flush=True)
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=model_path,
            tokens=tokens_path,
            num_threads=num_threads,
            sample_rate=16000,
            use_itn=use_itn,
            language=language if language else "",
            debug=False,
        )
        load_sec = time.perf_counter() - t0
        print(f"[SenseVoice] 로드 완료 ({load_sec:.2f}s)", flush=True)

    def transcribe_audio(self, audio_f32: np.ndarray, sample_rate: int = 16000) -> dict:
        t0 = time.perf_counter()
        stream = self.recognizer.create_stream()
        stream.accept_waveform(sample_rate, audio_f32)
        self.recognizer.decode_stream(stream)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        res = stream.result
        return {
            "text": res.text.strip(),
            "lang": getattr(res, "lang", ""),
            "emotion": getattr(res, "emotion", ""),
            "infer_ms": round(elapsed_ms, 1),
        }
