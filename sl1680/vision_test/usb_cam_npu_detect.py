#!/usr/bin/env python3
"""
SL1680 USB Camera + NPU (SyNAP YOLOv8s) People & Object Detection Test
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def find_usb_camera() -> str:
    for vdir in sorted(glob.glob("/sys/class/video4linux/video*")):
        try:
            with open(os.path.join(vdir, "index"), "r", encoding="utf-8") as f:
                if f.read().strip() != "0":
                    continue
            dev_link = os.path.realpath(os.path.join(vdir, "device"))
            with open(os.path.join(vdir, "name"), "r", encoding="utf-8") as f:
                name = f.read().strip()
            if "usb" in dev_link.lower() or "usb" in name.lower() or "camera" in name.lower():
                return f"/dev/{os.path.basename(vdir)}"
        except OSError:
            continue
    return "/dev/video8"


MODEL_PATH = "/usr/share/synap/models/object_detection/coco/model/yolov8s-640x384/model.synap"
LABELS_PATH = "/usr/share/synap/models/object_detection/coco/info.json"
DEFAULT_DEVICE = find_usb_camera()


def load_labels(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["labels"]


def capture_frame(device: str, out_path: str, width: int = 640, height: int = 480) -> None:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-f", "v4l2",
        "-input_format", "mjpeg",
        "-video_size", f"{width}x{height}",
        "-i", device,
        "-frames:v", "1",
        "-y", out_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not os.path.exists(out_path):
        raise RuntimeError(f"카메라 캡처 실패 ({device}): {res.stderr.strip()}")


def run_synap_od(image_path: str, model_path: str = MODEL_PATH) -> dict:
    cmd = ["synap_cli_od", "-m", model_path, image_path]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"synap_cli_od 실행 실패: {res.stderr.strip()}")

    stdout = res.stdout
    json_start = stdout.find("{")
    if json_start == -1:
        raise RuntimeError(f"JSON 출력을 찾을 수 없습니다:\n{stdout}")
    return json.loads(stdout[json_start:])


def draw_boxes(image_path: str, detections: list[dict], out_path: str) -> bool:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return False

    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    for det in detections:
        x, y, w, h = det["bbox"]
        label = det["label"]
        conf = det["confidence"]
        color = "#00FF00" if label == "person" else "#FF9900"
        draw.rectangle([x, y, x + w, y + h], outline=color, width=3)
        text = f"{label} {conf:.2f}"
        draw.text((x + 4, max(0, y - 12)), text, fill=color, font=font)

    img.save(out_path)
    return True


def detect_once(device: str, raw_img: str, out_img: str, labels: list[str], conf_thresh: float) -> list[dict]:
    t0 = time.time()
    capture_frame(device, raw_img)
    t_cap = (time.time() - t0) * 1000

    t1 = time.time()
    result = run_synap_od(raw_img)
    t_inf = (time.time() - t1) * 1000

    detections = []
    for item in result.get("items", []):
        conf = float(item.get("confidence", 0.0))
        if conf < conf_thresh:
            continue
        idx = int(item.get("class_index", -1))
        label = labels[idx] if 0 <= idx < len(labels) else f"class_{idx}"
        bb = item["bounding_box"]
        ox, oy = bb["origin"]["x"], bb["origin"]["y"]
        sx, sy = bb["size"]["x"], bb["size"]["y"]
        detections.append({
            "label": label,
            "confidence": conf,
            "bbox": (ox, oy, sx, sy),
        })

    people = [d for d in detections if d["label"] == "person"]
    others = [d for d in detections if d["label"] != "person"]

    print(f"[캡처: {t_cap:.1f}ms | NPU 추론: {t_inf:.1f}ms] 총 {len(detections)}개 감지 (사람: {len(people)}, 기타 사물: {len(others)})")
    for d in detections:
        x, y, w, h = d["bbox"]
        print(f"  - {d['label']:<15} conf={d['confidence']:.3f}  bbox=(x={x}, y={y}, w={w}, h={h})")

    if detections and draw_boxes(raw_img, detections, out_img):
        print(f"  -> 결과 이미지 저장: {out_img}")

    return detections


def main():
    parser = argparse.ArgumentParser(description="SL1680 USB Camera + NPU Object/Person Detection")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="USB 카메라 장치 경로 (기본: /dev/video4)")
    parser.add_argument("--conf", type=float, default=0.40, help="신뢰도 임계값 (기본: 0.40)")
    parser.add_argument("--frames", type=int, default=1, help="연속 감지 프레임 수 (0이면 Ctrl+C까지 무한 반복)")
    parser.add_argument("--out-dir", default="/home/debian/nfs/vision_test/output", help="결과 이미지 저장 폴더")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_img = str(out_dir / "capture.jpg")
    out_img = str(out_dir / "detected.jpg")

    labels = load_labels(LABELS_PATH)
    count = 0
    try:
        while args.frames == 0 or count < args.frames:
            count += 1
            print(f"\n--- Frame {count} ---")
            detect_once(args.device, raw_img, out_img, labels, args.conf)
    except KeyboardInterrupt:
        print("\n사용자에 의해 중단되었습니다.")


if __name__ == "__main__":
    main()
