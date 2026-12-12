# Synaptics SL1680 Edge AI Demo Suite

Synaptics SL1680 RDK 보드(Debian 12 Bookworm) 환경에서 클라우드 연결 없이 온디바이스로 구동되는 멀티모달 Edge AI 데모 모음입니다.

## 디렉터리 구조

```text
sl1680/
├── elevator_demo/          # 엘리베이터 안전 모니터링 (Pose + Audio/SenseVoice STT + 로컬 LLM 브리핑)
│   ├── elevator_monitor.py
│   ├── run_elevator_demo.sh
│   └── config.json
├── llm/                    # 온디바이스 Qwen2.5 로컬 LLM CLI 및 웹 채팅 서버
│   ├── web.py
│   ├── chat.py
│   ├── start_web.sh
│   ├── stop_web.sh
│   └── chat.sh
├── stt/                    # 실시간 음성인식 (SenseVoice Small INT8 + XVF3800/ALSA VAD)
│   ├── stt_npu_demo.py
│   ├── audio_vad.py
│   ├── sensevoice_stt.py
│   ├── run_stt_demo.sh
│   └── legacy/             # 초기 Whisper Tiny NPU/ONNX 실험 코드 보관
│       ├── whisper_hybrid_stt.py
│       ├── whisper_onnx_stt.py
│       ├── mel_preprocess.py
│       └── synap_npu_runner.py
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
SyNAP NPU 인체 자세(YOLOv8s-Pose) 추론과 XMOS XVF3800(`plughw:2,0`) 오디오·**SenseVoice Small 한국어 STT**를 결합해 쓰러짐(`FALL`), 고성 비명(`SCREAM`), 구조 요청 음성 키워드(`"사람 살려"`, `"도와줘"`, `"119"`, `"갇혔어요"`, `"불이야"` 등), 다툼(`FIGHT`)을 실시간 감지합니다.
- **다툼(`FIGHT`) 오디오 필수 복합 판별:** 혼잡한 엘리베이터에서 여러 탑승객이 단순히 겹쳐 서 있는 경우의 오탐을 차단하기 위해, **오디오 단서(고성·비명, `loud_mult`/`loud_rms_min` 기준을 초과하는 주변 충격음·고함, 또는 SenseVoice STT 욕설·폭언 감지) 중 최소 1개 이상이 동반될 때만** 2인 이상 근접·신체 접촉·공격 자세·격렬한 움직임 점수를 결합해 다툼 경보를 발령합니다.
- **실시간 오디오 디바이스 선택 메뉴:** 좌측 하단의 `Record`(마이크 입력) 및 `Play`(경고음 스피커 출력) 드롭다운 메뉴와 `새로고침` 버튼을 통해 실행 중에도 ALSA 입출력 장치를 즉시 전환하고 `config.json`에 자동 저장할 수 있습니다.
- **디스플레이 및 관제 연동:** `1280×720` 화면 해상도에 맞춰 비율 유지 영상 스케일링 및 하단 컨트롤 바 레이아웃이 적용되어 있으며, 경보 발생 시 전·중·후 3단계 스냅샷 캡처와 로컬 LLM(`127.0.0.1:8080`, `max_tokens=160`) 관제 상황 브리핑(`llm_reports.jsonl`)을 수행합니다.
```bash
cd ~/nfs/elevator_demo
./run_elevator_demo.sh
```

### 3. 실시간 음성인식 (`sl1680/stt`) & 비전 데모 (`sl1680/vision_test`)
`audio_vad.py`는 연결된 USB 오디오 장치 중 **XMOS XVF3800(`VID 20b1` / `Processor`)**을 최우선으로 자동 선택하며, `run_stt_demo.sh`는 작은 음성도 안정적으로 포착할 수 있도록 기본 VAD 임계값 `--threshold 220`으로 실행됩니다. 필요 시 `--device` 옵션으로 특정 ALSA 캡처 장치를 직접 지정할 수 있습니다.
```bash
# 실시간 STT 데모 (기본: XVF3800 우선 선택, --lang ko --threshold 220)
cd ~/nfs/stt && ./run_stt_demo.sh

# 특정 오디오 장치 지정 실행 예시
cd ~/nfs/stt && ./run_stt_demo.sh --device plughw:0,0

# USB 카메라 객체/얼굴 인식 윈도우
cd ~/nfs/vision_test && ./run_cam_window.sh
```

## 참고 사항
- 용량 제한 및 개인정보 보호를 위해 GGUF/SyNAP/ONNX 모델 바이너리, Python 가상환경(`.venv`), 캡처 스냅샷(`snapshots/*.jpg`), 얼굴 등록 DB(`faces_db.json`)는 `.gitignore`로 제외되어 있습니다.
