# Synaptics SL1680 Edge AI Demo Suite

Synaptics SL1680 RDK 보드(Debian 12 Bookworm) 환경에서 클라우드 연결 없이 온디바이스로 구동되는 멀티모달 Edge AI 데모 모음입니다.

## 디렉터리 구조

```text
sl1680/
├── elevator_demo/          # 엘리베이터 안전 모니터링 (Pose + Audio + 로컬 LLM 브리핑)
│   ├── elevator_monitor.py
│   ├── run_elevator_demo.sh
│   └── config.json
├── llm/                    # 온디바이스 Qwen2.5 로컬 LLM CLI 및 웹 채팅 서버
│   ├── web.py
│   ├── chat.py
│   ├── start_web.sh
│   ├── stop_web.sh
│   └── chat.sh
├── stt/                    # NPU/ONNX 음성인식 (Whisper, SenseVoiceSmall, ALSA VAD)
│   ├── stt_npu_demo.py
│   ├── audio_vad.py
│   ├── sensevoice_stt.py
│   ├── whisper_hybrid_stt.py
│   ├── whisper_onnx_stt.py
│   ├── mel_preprocess.py
│   ├── synap_npu_runner.py
│   └── run_stt_demo.sh
└── vision_test/            # USB 카메라 NPU 객체/인원/얼굴 인식 데모
    ├── cam_window.py
    ├── usb_cam_npu_detect.py
    ├── local_detect.py
    ├── run_cam_window.sh
    └── run_detect.sh
```

## 주요 모듈 실행 방법

### 1. 로컬 LLM 서버 기동 (`sl1680/llm`)
Qwen2.5-0.5B-Instruct(GGUF) 기반 HTTP SSE 서버(`127.0.0.1:8080`)를 백그라운드로 실행합니다.
```bash
cd ~/nfs/llm
./start_web.sh
```

### 2. 엘리베이터 안전 모니터링 데모 (`sl1680/elevator_demo`)
SyNAP NPU 인체 자세(YOLOv8s-Pose) 추론과 USB 마이크 오디오 분석을 결합해 쓰러짐(`FALL`), 비명(`SCREAM`), 다툼(`FIGHT`)을 실시간 감지하고, 전·중·후 3단계 스냅샷 캡처 및 로컬 LLM 관제 상황 요약을 수행합니다.
```bash
cd ~/nfs/elevator_demo
./run_elevator_demo.sh
```

### 3. 실시간 음성인식 (`sl1680/stt`) & 비전 데모 (`sl1680/vision_test`)
```bash
# 실시간 STT 데모
cd ~/nfs/stt && ./run_stt_demo.sh

# USB 카메라 객체/얼굴 인식 윈도우
cd ~/nfs/vision_test && ./run_cam_window.sh
```

## 참고 사항
- 용량 제한 및 개인정보 보호를 위해 GGUF/SyNAP/ONNX 모델 바이너리, Python 가상환경(`.venv`), 캡처 스냅샷(`snapshots/*.jpg`), 얼굴 등록 DB(`faces_db.json`)는 `.gitignore`로 제외되어 있습니다.
