#!/usr/bin/env python3
"""
Synaptics SL1680 SyNAP 3.2.0 NPU 추론 연동 래퍼
- /dev/synap 및 libsynapnb.so 기반 하드웨어 가속 실행
- .synap 모델이 배치되면 실제 STT 인코더/CTC 추론을 수행하고,
  모델 미배치 시 기본 탑재 .synap 모델로 NPU 파이프라인 벤치마크 검증 모드로 동작
"""
import glob
import os
import re
import subprocess
import time
import numpy as np


class SynapNpuEngine:
    def __init__(self, model_path: str | None = None, work_dir: str = "/home/debian/nfs/stt/tmp"):
        self.work_dir = work_dir
        os.makedirs(self.work_dir, exist_ok=True)
        self.model_path = self._resolve_model(model_path)
        self.is_stt_model = "models/" in self.model_path and "/usr/share/synap" not in self.model_path

    def _resolve_model(self, model_path: str | None) -> str:
        if model_path and os.path.exists(model_path):
            return model_path

        # 1) /home/debian/nfs/stt/models/ 내 사용자 변환 STT .synap 모델 우선 탐색
        custom_models = sorted(glob.glob("/home/debian/nfs/stt/models/*.synap"))
        if custom_models:
            return custom_models[0]

        # 2) 폴백: 시스템 기본 탑재 .synap 모델 (NPU 파이프라인 동작 검증용)
        fallback = "/usr/share/synap/models/image_classification/imagenet/model/mobilenet_v1_0.25_224_quant/model.synap"
        if os.path.exists(fallback):
            return fallback

        raise FileNotFoundError("실행 가능한 .synap 모델을 찾을 수 없습니다.")

    def infer_mel(self, mel_tensor: np.ndarray) -> dict:
        """
        입력: mel_tensor shape=(1, 80, 3000), dtype=float32
        반환: NPU 추론 레이턴시(ms) 및 출력 텐서/디코딩 결과
        """
        t0 = time.perf_counter()

        if self.is_stt_model:
            input_bin = os.path.join(self.work_dir, "mel_input.raw")
            mel_tensor.astype(np.float32).tofile(input_bin)
            cmd = [
                "synap_cli",
                "-m", self.model_path,
                "--dump-out",
                input_bin,
            ]
        else:
            # STT 모델 미배치 시: NPU 하드웨어 추론 지연시간 및 파이프라인 검증용 실행
            cmd = [
                "synap_cli",
                "-m", self.model_path,
                "-r", "1",
                "random",
            ]

        proc = subprocess.run(
            cmd,
            cwd=self.work_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # synap_cli 출력에서 NPU 순수 추론 시간 파싱
        npu_ms = None
        m = re.search(r"([0-9]+\.[0-9]+)\s*ms", proc.stdout + proc.stderr)
        if m:
            npu_ms = float(m.group(1))

        out_arrays = []
        if self.is_stt_model:
            for out_file in sorted(glob.glob(os.path.join(self.work_dir, "output_*.dat"))):
                arr = np.fromfile(out_file, dtype=np.float32)
                out_arrays.append(arr)
                os.remove(out_file)

        return {
            "returncode": proc.returncode,
            "total_ms": round(elapsed_ms, 2),
            "npu_ms": npu_ms,
            "is_stt_model": self.is_stt_model,
            "model_path": self.model_path,
            "outputs": out_arrays,
            "raw_log": (proc.stdout + proc.stderr).strip(),
        }
