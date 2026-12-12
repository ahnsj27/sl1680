import collections
import queue
import threading
import time
import numpy as np

SAMPLE_RATE = 16000
CHUNK_MS = 80
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_MS / 1000)


class UtteranceVadBuffer:
    """16kHz / 80ms PCM(int16) 청크 스트림을 발화 단위로 묶어 float32 오디오를 생성"""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        chunk_ms: int = CHUNK_MS,
        pre_roll_ms: int = 400,
        min_speech_sec: float = 0.5,
        max_speech_sec: float = 6.0,
        silence_tail_sec: float = 0.64,
        min_voiced_chunks: int = 3,
        min_vad_gate: float = 220.0,
        vad_mult: float = 1.45,
    ):
        self.sample_rate = sample_rate
        self.chunk_ms = chunk_ms
        self.pre_roll: collections.deque[np.ndarray] = collections.deque(
            maxlen=max(1, pre_roll_ms // chunk_ms)
        )
        self.min_speech_samples = int(sample_rate * min_speech_sec)
        self.max_speech_samples = int(sample_rate * max_speech_sec)
        self.silence_limit_chunks = max(1, int(round((silence_tail_sec * 1000.0) / chunk_ms)))
        self.min_voiced_chunks = min_voiced_chunks
        self.min_vad_gate = min_vad_gate
        self.vad_mult = vad_mult

        self._speech_chunks: list[np.ndarray] = []
        self._in_speech = False
        self._silence_chunks = 0
        self._voiced_chunks = 0
        self._collected_samples = 0

    @staticmethod
    def compute_rms(chunk_i16: np.ndarray) -> float:
        x = chunk_i16.astype(np.float32)
        x = x - float(np.mean(x))
        return float(np.sqrt(np.mean(x * x))) if x.size > 0 else 0.0

    def reset(self):
        self._speech_chunks.clear()
        self._in_speech = False
        self._silence_chunks = 0
        self._voiced_chunks = 0
        self._collected_samples = 0

    def feed_chunk(self, chunk_i16: np.ndarray, baseline_rms: float) -> np.ndarray | None:
        if chunk_i16 is None or chunk_i16.size == 0:
            return None

        pcm = np.asarray(chunk_i16, dtype=np.int16).reshape(-1)
        rms = self.compute_rms(pcm)
        vad_gate = max(baseline_rms * self.vad_mult, self.min_vad_gate)
        is_voiced = rms >= vad_gate

        if not self._in_speech:
            self.pre_roll.append(pcm)
            if is_voiced:
                self._in_speech = True
                self._silence_chunks = 0
                self._voiced_chunks = 1
                self._speech_chunks = list(self.pre_roll)
                self._collected_samples = sum(len(c) for c in self._speech_chunks)
                self.pre_roll.clear()
            return None

        self._speech_chunks.append(pcm)
        self._collected_samples += len(pcm)
        if is_voiced:
            self._silence_chunks = 0
            self._voiced_chunks += 1
        else:
            self._silence_chunks += 1

        reached_end = (
            self._silence_chunks >= self.silence_limit_chunks
            or self._collected_samples >= self.max_speech_samples
        )
        if not reached_end:
            return None

        utterance_f32: np.ndarray | None = None
        if self._collected_samples >= self.min_speech_samples and self._voiced_chunks >= self.min_voiced_chunks:
            merged_i16 = np.concatenate(self._speech_chunks)
            utterance_f32 = merged_i16.astype(np.float32) / 32768.0

        self.reset()
        return utterance_f32


class VadSttDispatcher:
    """마이크 청크 스트림과 SenseVoice STT 워커 스레드를 연결하는 디스패처"""

    def __init__(self, stt_engine, queue_size: int = 4, on_transcript=None):
        self.stt_engine = stt_engine
        self.stt_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=queue_size)
        self.on_transcript = on_transcript
        self.buffer = UtteranceVadBuffer()
        self.baseline_rms = 300.0
        self._running = threading.Event()
        self._running.set()
        self._worker_thread = threading.Thread(target=self._stt_loop, daemon=True)
        self._worker_thread.start()

    def enqueue_utterance(self, audio_f32: np.ndarray):
        if self.stt_queue.full():
            try:
                self.stt_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self.stt_queue.put_nowait(audio_f32)
        except queue.Full:
            pass

    def process_mic_chunk(self, chunk_i16: np.ndarray, is_high_noise: bool = False):
        rms = self.buffer.compute_rms(chunk_i16)
        if not is_high_noise and rms < self.baseline_rms * 2.2:
            self.baseline_rms = 0.96 * self.baseline_rms + 0.04 * max(rms, 180.0)

        utterance = self.buffer.feed_chunk(chunk_i16, self.baseline_rms)
        if utterance is not None:
            self.enqueue_utterance(utterance)

    def _stt_loop(self):
        while self._running.is_set():
            try:
                audio_f32 = self.stt_queue.get(timeout=0.3)
            except queue.Empty:
                continue
            if not self._running.is_set():
                break
            try:
                t0 = time.perf_counter()
                result = self.stt_engine.transcribe_audio(audio_f32, SAMPLE_RATE)
                infer_ms = (time.perf_counter() - t0) * 1000.0
                text = (result.get("text") or "").strip()
                if text and self.on_transcript:
                    self.on_transcript(text, infer_ms)
            except Exception as exc:
                if self.on_transcript:
                    self.on_transcript(f"[STT 오류] {exc}", 0.0)

    def stop(self):
        self._running.clear()
        self.buffer.reset()
        self._worker_thread.join(timeout=1.0)


if __name__ == "__main__":
    class DummyStt:
        def transcribe_audio(self, _audio, _sr):
            return {"text": "도와주세요"}

    seen = []
    disp = VadSttDispatcher(DummyStt(), on_transcript=lambda txt, ms: seen.append((txt, round(ms, 2))))
    rng = np.random.default_rng(42)
    silent = (rng.standard_normal(CHUNK_SAMPLES) * 30).astype(np.int16)
    voiced = (np.sin(2 * np.pi * 440 * np.arange(CHUNK_SAMPLES) / SAMPLE_RATE) * 4000).astype(np.int16)

    for _ in range(6):
        disp.process_mic_chunk(silent)
    for _ in range(10):
        disp.process_mic_chunk(voiced)
    for _ in range(10):
        disp.process_mic_chunk(silent)

    time.sleep(0.5)
    disp.stop()
    print("VAD+STT test result:", seen)
