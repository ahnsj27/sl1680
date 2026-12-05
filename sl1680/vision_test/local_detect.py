import time, cv2
from ultralytics import YOLO

CAMERA_INDEX = 4
model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 15)

if not cap.isOpened():
    raise RuntimeError(f"카메라(/dev/video{CAMERA_INDEX})를 열 수 없습니다.")

print(f"로컬 USB 카메라(/dev/video{CAMERA_INDEX}) 탐지 시작... 종료하려면 Ctrl+C를 누르세요.")
prev_time = time.time()
show_gui = True

try:
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("[경고] 프레임을 읽지 못했습니다.")
            time.sleep(0.2)
            continue
        results = model.predict(source=frame, conf=0.45, imgsz=480, verbose=False)
        result = results[0]
        labels = [model.names[int(box.cls[0])] for box in result.boxes]
        person_count = sum(1 for name in labels if name == "person")
        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        print(f"FPS: {fps:.1f} | Persons: {person_count} | Objects: {labels}")
        if show_gui:
            try:
                annotated = result.plot()
                cv2.imshow("Local UVC Detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            except cv2.error:
                print("[안내] 디스플레이(GUI)를 열 수 없어 콘솔 출력 모드로 전환합니다.")
                show_gui = False
except KeyboardInterrupt:
    print("\n탐지를 종료합니다.")
finally:
    cap.release()
    cv2.destroyAllWindows()
