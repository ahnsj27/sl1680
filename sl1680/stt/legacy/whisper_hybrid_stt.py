#!/usr/bin/env python3
"""
Synaptics SL1680 NPU(Encoder) + CPU(Decoder) 하이브리드 실시간 한국어/영어 STT 엔진
- Encoder: whisper_tiny_encoder.synap (SyNAP 3.2.0 NPU 하드웨어 가속)
- Decoder: decoder_model.onnx + decoder_with_past_model.onnx (ONNX Runtime KV-Cache + 잡음 토큰 필터)
"""
import json
import os
import re
import subprocess
import time
import zipfile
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
# 첫 디코딩 스텝에서 단일 알파벳 잡음('p'=280, 'B'=363 등) 및 공백(220) 편향 억제
WHISPER_BEGIN_SUPPRESS_TOKENS = [220, 280, 363, 50257]


class WhisperHybridSTT:
    def __init__(
        self,
        model_dir: str = "/home/debian/nfs/stt/models",
        work_dir: str = "/home/debian/nfs/stt/tmp",
        language: str = "ko",
        task: str = "transcribe",
        max_new_tokens: int = 96,
    ):
        self.model_dir = model_dir
        self.work_dir = work_dir
        self.language = language
        os.makedirs(self.work_dir, exist_ok=True)

        self.encoder_synap = os.path.join(model_dir, "whisper_tiny_encoder.synap")
        self.decoder_init_onnx = os.path.join(model_dir, "decoder_model.onnx")
        self.decoder_past_onnx = os.path.join(model_dir, "decoder_with_past_model.onnx")
        self.tokenizer_json = os.path.join(model_dir, "tokenizer.json")

        for p in [self.encoder_synap, self.decoder_init_onnx, self.decoder_past_onnx, self.tokenizer_json]:
            if not os.path.exists(p):
                raise FileNotFoundError(f"필수 모델 파일이 없습니다: {p}")

        self.in_scale, self.in_zp = self._read_synap_input_quant(self.encoder_synap)
        print(f"[NPU] Encoder 양자화 파라미터 로드: scale={self.in_scale:.6f}, zero_point={self.in_zp}", flush=True)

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

        print("[CPU] Whisper Decoder ONNX 세션 로딩 중...", flush=True)
        t0 = time.perf_counter()
        self.dec_init_sess = ort.InferenceSession(self.decoder_init_onnx, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        self.dec_past_sess = ort.InferenceSession(self.decoder_past_onnx, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        print(f"[CPU] Decoder 로드 완료 ({(time.perf_counter() - t0):.2f}s)", flush=True)

    def _tok_id(self, token_str: str) -> int:
        tid = self.tokenizer.token_to_id(token_str)
        if tid is None:
            raise ValueError(f"토크나이저에서 특수 토큰을 찾을 수 없습니다: {token_str}")
        return int(tid)

    @staticmethod
    def _read_synap_input_quant(synap_path: str) -> tuple[float, int]:
        with zipfile.ZipFile(synap_path, "r") as zf:
            meta = json.loads(zf.read("0/model.json").decode("utf-8"))
        inp = next(iter(meta["Inputs"].values()))
        q = inp["quantize"]
        return float(q["scale"]), int(q["zero_point"])

    def encode_npu(self, mel_f32: np.ndarray) -> tuple[np.ndarray, float]:
        mel_u8 = np.clip(np.round(mel_f32 / self.in_scale) + self.in_zp, 0, 255).astype(np.uint8)
        in_raw = os.path.join(self.work_dir, "mel_u8.dat")
        mel_u8.tofile(in_raw)

        for old_out in os.listdir(self.work_dir):
            if old_out.startswith("output_") and old_out.endswith(".dat"):
                os.remove(os.path.join(self.work_dir, old_out))

        t0 = time.perf_counter()
        proc = subprocess.run(
            ["synap_cli", "-m", self.encoder_synap, "--dump-out", in_raw],
            cwd=self.work_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            raise RuntimeError(f"synap_cli 실행 실패: {proc.stdout}\n{proc.stderr}")

        npu_ms = wall_ms
        m = re.search(r"Predict #0:\s*([0-9]+\.[0-9]+)\s*ms", proc.stdout)
        if m:
            npu_ms = float(m.group(1))

        out_path = os.path.join(self.work_dir, "output_float_0.dat")
        if not os.path.exists(out_path):
            raise FileNotFoundError("NPU 출력 텐서(output_float_0.dat)가 생성되지 않았습니다.")

        enc_out = np.fromfile(out_path, dtype=np.float32).reshape(1, 1500, 384)
        return enc_out, npu_ms

    @staticmethod
    def _clean_output_text(text: str, language: str) -> str:
        # 깨진 UTF-8 대체 문자() 및 무의미한 1~2글자 영문/기호 잡음 제거
        cleaned = text.replace("\ufffd", "").strip()
        if not cleaned:
            return ""
        if language == "ko" and re.fullmatch(r"[A-Za-z0-9\W_]{1,3}", cleaned):
            return ""
        return cleaned

    def decode_cpu(self, encoder_hidden_states: np.ndarray) -> tuple[str, float]:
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

            if len(generated_ids) >= 4 and len(set(generated_ids[-4:])) == 1:
                generated_ids = generated_ids[:-3]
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

        raw_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        text = self._clean_output_text(raw_text, self.language)
        dec_ms = (time.perf_counter() - t0) * 1000.0
        return text, dec_ms

    def transcribe_mel(self, mel_f32: np.ndarray) -> dict:
        enc_hidden, npu_ms = self.encode_npu(mel_f32)
        text, dec_ms = self.decode_cpu(enc_hidden)
        return {
            "text": text,
            "npu_ms": round(npu_ms, 1),
            "dec_ms": round(dec_ms, 1),
            "total_ms": round(npu_ms + dec_ms, 1),
        }
