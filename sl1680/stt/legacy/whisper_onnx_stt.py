#!/usr/bin/env python3
"""
Synaptics SL1680 ONNX Runtime (Encoder + Decoder KV-Cache) 실시간 한국어/영어 STT 엔진
- Encoder: encoder_model.onnx (FP32 CPU 추론, NPU uint8 양자화 손실 회피)
- Decoder: decoder_model.onnx + decoder_with_past_model.onnx (KV-Cache + Whisper SuppressTokens)
"""
import os
import time
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

WHISPER_SUPPRESS_TOKENS = [
    1, 2, 7, 8, 9, 10, 14, 25, 26, 27, 28, 29, 31, 58, 59, 60, 61, 62, 63,
    90, 91, 92, 93, 359, 503, 522, 542, 873, 893, 902, 918, 922, 931, 1350,
    1853, 1982, 2460, 2627, 3246, 3253, 3268, 3536, 3846, 3961, 4183, 4667,
    6585, 6647, 7273, 9061, 9383, 10428, 10929, 11938, 12033, 12331, 12562,
    13793, 14157, 14635, 15265, 15618, 16553, 16604, 18362, 18956, 20075,
    21675, 22520, 26130, 26161, 26435, 28279, 29464, 31650, 32302, 32470,
    36865, 42863, 47425, 49870, 50254, 50258, 50358, 50359, 50360, 50361, 50362,
]
WHISPER_BEGIN_SUPPRESS_TOKENS = [220, 50257]


class WhisperOnnxSTT:
    def __init__(
        self,
        model_dir: str = "/home/debian/nfs/stt/models",
        language: str = "ko",
        task: str = "transcribe",
        max_new_tokens: int = 128,
    ):
        self.model_dir = model_dir
        self.language = language

        self.encoder_onnx = os.path.join(model_dir, "encoder_model.onnx")
        self.decoder_init_onnx = os.path.join(model_dir, "decoder_model.onnx")
        self.decoder_past_onnx = os.path.join(model_dir, "decoder_with_past_model.onnx")
        self.tokenizer_json = os.path.join(model_dir, "tokenizer.json")

        missing = [
            p for p in [self.encoder_onnx, self.decoder_init_onnx, self.decoder_past_onnx, self.tokenizer_json]
            if not os.path.exists(p)
        ]
        if missing:
            raise FileNotFoundError(
                "필수 ONNX/토크나이저 파일이 없습니다: "
                + ", ".join(missing)
                + "\n먼저 billylinux의 whisper_tiny_onnx/encoder_model.onnx 파일을 /home/debian/nfs/stt/models/ 로 복사하세요."
            )

        self.tokenizer = Tokenizer.from_file(self.tokenizer_json)
        self.sot_id = self._tok_id("<|startoftranscript|>")
        self.eot_id = self._tok_id("<|endoftext|>")
        self.lang_id = self._tok_id(f"<|{language}|>")
        self.task_id = self._tok_id(f"<|{task}|>")
        self.no_ts_id = self._tok_id("<|notimestamps|>")
        self.prompt_ids = [self.sot_id, self.lang_id, self.task_id, self.no_ts_id]
        self.max_new_tokens = max_new_tokens

        self.suppress_mask = np.zeros(51865, dtype=bool)
        self.suppress_mask[WHISPER_SUPPRESS_TOKENS] = True
        self.suppress_mask[50259:50364] = True
        self.suppress_mask[50364:] = True

        self.begin_suppress_mask = self.suppress_mask.copy()
        self.begin_suppress_mask[WHISPER_BEGIN_SUPPRESS_TOKENS] = True

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        print("[ORT] Whisper Encoder + Decoder ONNX 세션 로딩 중...", flush=True)
        t0 = time.perf_counter()
        self.enc_sess = ort.InferenceSession(self.encoder_onnx, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        self.dec_init_sess = ort.InferenceSession(self.decoder_init_onnx, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        self.dec_past_sess = ort.InferenceSession(self.decoder_past_onnx, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        print(f"[ORT] 세션 로드 완료 ({(time.perf_counter() - t0):.2f}s)", flush=True)

    def _tok_id(self, token_str: str) -> int:
        tid = self.tokenizer.token_to_id(token_str)
        if tid is None:
            raise ValueError(f"토크나이저에서 특수 토큰을 찾을 수 없습니다: {token_str}")
        return int(tid)

    def encode_onnx(self, mel_f32: np.ndarray) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        enc_out = self.enc_sess.run(None, {"input_features": mel_f32.astype(np.float32)})[0]
        enc_ms = (time.perf_counter() - t0) * 1000.0
        return enc_out, enc_ms

    def decode_onnx(self, encoder_hidden_states: np.ndarray) -> tuple[str, float]:
        t0 = time.perf_counter()
        input_ids = np.array([self.prompt_ids], dtype=np.int64)

        init_outputs = self.dec_init_sess.run(
            None,
            {
                "input_ids": input_ids,
                "encoder_hidden_states": encoder_hidden_states,
            },
        )
        logits = init_outputs[0][0, -1, :].copy()
        logits[self.begin_suppress_mask] = -np.inf
        next_token = int(np.argmax(logits))

        past_kvs = init_outputs[1:]
        generated_ids = []

        enc_kv_map = {}
        dec_kv_map = {}
        for layer_idx in range(4):
            base = layer_idx * 4
            dec_kv_map[f"past_key_values.{layer_idx}.decoder.key"] = past_kvs[base + 0]
            dec_kv_map[f"past_key_values.{layer_idx}.decoder.value"] = past_kvs[base + 1]
            enc_kv_map[f"past_key_values.{layer_idx}.encoder.key"] = past_kvs[base + 2]
            enc_kv_map[f"past_key_values.{layer_idx}.encoder.value"] = past_kvs[base + 3]

        for _ in range(self.max_new_tokens):
            if next_token == self.eot_id:
                break
            generated_ids.append(next_token)

            if len(generated_ids) >= 5 and len(set(generated_ids[-5:])) == 1:
                generated_ids = generated_ids[:-4]
                break

            feed = {"input_ids": np.array([[next_token]], dtype=np.int64)}
            feed.update(dec_kv_map)
            feed.update(enc_kv_map)

            step_outputs = self.dec_past_sess.run(None, feed)
            step_logits = step_outputs[0][0, -1, :].copy()
            step_logits[self.suppress_mask] = -np.inf
            new_dec_kvs = step_outputs[1:]

            for layer_idx in range(4):
                dec_kv_map[f"past_key_values.{layer_idx}.decoder.key"] = new_dec_kvs[layer_idx * 2 + 0]
                dec_kv_map[f"past_key_values.{layer_idx}.decoder.value"] = new_dec_kvs[layer_idx * 2 + 1]

            next_token = int(np.argmax(step_logits))

        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).replace("\ufffd", "").strip()
        dec_ms = (time.perf_counter() - t0) * 1000.0
        return text, dec_ms

    def transcribe_mel(self, mel_f32: np.ndarray) -> dict:
        enc_hidden, enc_ms = self.encode_onnx(mel_f32)
        text, dec_ms = self.decode_onnx(enc_hidden)
        return {
            "text": text,
            "enc_ms": round(enc_ms, 1),
            "dec_ms": round(dec_ms, 1),
            "total_ms": round(enc_ms + dec_ms, 1),
        }
