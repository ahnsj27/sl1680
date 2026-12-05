#!/usr/bin/env python3
"""
SL1680 USB Camera Live Viewer + NPU (SyNAP YOLOv8s + YOLOv5s-Face + ArcFace)
People, Face Recognition (Register & Match) & Object Detection
"""

import glob
import json
import math
import os
import struct
import subprocess
import threading
import time
import tkinter as tk
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageTk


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


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEVICE = find_usb_camera()
WIDTH = 640
HEIGHT = 480
FPS = 30
FRAME_BYTES = WIDTH * HEIGHT * 3

MODEL_PATH = "/usr/share/synap/models/object_detection/coco/model/yolov8s-640x384/model.synap"
LABELS_PATH = "/usr/share/synap/models/object_detection/coco/info.json"
FACE_MODEL_PATH = "/usr/share/synap/models/object_detection/face/model/yolov5s_face_640x480_onnx_mq/model.synap"
ARCFACE_MODEL_PATH = "/usr/share/synap/models/object_recognition/face/model/arcface_quant/model.synap"

FACES_DB_PATH = os.path.join(SCRIPT_DIR, "faces_db.json")
FACES_THUMB_DIR = os.path.join(SCRIPT_DIR, "face_thumbs")
TMP_FRAME_PATH = "/dev/shm/sl1680_npu_frame.jpg"
TMP_ARC_DIR = "/dev/shm/sl1680_arc"
TMP_FACE_CROP = "/dev/shm/sl1680_face_crop.jpg"

CONF_THRESH = 0.25
FACE_CONF_THRESH = 0.40
FACE_MATCH_THRESH = 0.45


def load_labels(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["labels"]


def run_synap_od(model_path: str, image_path: str, score_thresh: float) -> list[dict]:
    res = subprocess.run(
        [
            "synap_cli_od",
            "-m", model_path,
            "--score-threshold", str(score_thresh),
            image_path,
        ],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if res.returncode != 0:
        return []
    idx = res.stdout.find("{")
    if idx == -1:
        return []
    return json.loads(res.stdout[idx:]).get("items", [])


def crop_face(img: Image.Image, bbox: tuple[int, int, int, int], pad_ratio: float = 0.15) -> Image.Image:
    x, y, w, h = bbox
    pw = int(w * pad_ratio)
    ph = int(h * pad_ratio)
    x1 = max(0, x - pw)
    y1 = max(0, y - ph)
    x2 = min(img.width, x + w + pw)
    y2 = min(img.height, y + h + ph)
    return img.crop((x1, y1, x2, y2))


def extract_face_embedding(face_img: Image.Image) -> list[float] | None:
    os.makedirs(TMP_ARC_DIR, exist_ok=True)
    resized = face_img.convert("RGB").resize((112, 112), Image.Resampling.BILINEAR)
    resized.save(TMP_FACE_CROP, format="JPEG", quality=95)
    res = subprocess.run(
        ["synap_cli", "-m", ARCFACE_MODEL_PATH, "--dump-out", TMP_FACE_CROP],
        cwd=TMP_ARC_DIR,
        capture_output=True,
        text=True,
        timeout=5,
    )
    out_file = os.path.join(TMP_ARC_DIR, "output_float_0.dat")
    if res.returncode != 0 or not os.path.exists(out_file):
        return None
    with open(out_file, "rb") as f:
        data = f.read(2048)
    if len(data) < 2048:
        return None
    vec = struct.unpack("512f", data)
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine_sim(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class CameraNPUWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("SL1680 USB Camera + NPU AI (Person / Face / Object)")
        self.root.geometry("940x560+60+50")
        self.root.minsize(600, 380)
        self.root.resizable(True, True)
        self.root.protocol("WM_DELETE_WINDOW", self.quit_app)
        self.root.bind("<Escape>", lambda _e: self.quit_app())

        self.running = True
        self.ai_enabled = True
        self.latest_frame = None
        self.ai_input_frame = None
        self.latest_detections = []
        self.latest_faces = []
        self.last_npu_ms = 0.0
        self.view_w = WIDTH
        self.view_h = HEIGHT

        self.frame_lock = threading.Lock()
        self.det_lock = threading.Lock()
        self.db_lock = threading.Lock()
        self.npu_lock = threading.Lock()

        self.labels = load_labels(LABELS_PATH)
        self.font = ImageFont.load_default()
        self.photo = None
        self.thumb_photo = None
        self.faces_db = self._load_faces_db()

        # --- 우측 얼굴 등록 및 목록 패널 ---
        right_panel = tk.Frame(root, width=245, bd=1, relief=tk.GROOVE, padx=10, pady=10)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 10), pady=10)
        right_panel.pack_propagate(False)

        tk.Label(right_panel, text="사람 얼굴 등록", font=("Sans", 11, "bold")).pack(anchor="w")

        tk.Label(right_panel, text="이름:", font=("Sans", 9)).pack(anchor="w", pady=(8, 2))
        self.name_var = tk.StringVar()
        self.name_entry = tk.Entry(right_panel, textvariable=self.name_var, font=("Sans", 10))
        self.name_entry.pack(fill=tk.X)
        self.name_entry.bind("<Return>", lambda _e: self.register_current_face())

        self.reg_btn = tk.Button(
            right_panel,
            text="현재 얼굴 등록",
            command=self.register_current_face,
            bg="#1f6feb",
            fg="white",
            activebackground="#1158c7",
            activeforeground="white",
            font=("Sans", 10, "bold"),
            pady=5,
        )
        self.reg_btn.pack(fill=tk.X, pady=(6, 4))

        self.reg_msg_label = tk.Label(
            right_panel,
            text="카메라 앞 얼굴을 등록하세요.",
            font=("Sans", 8),
            fg="#555555",
            wraplength=220,
            justify=tk.LEFT,
        )
        self.reg_msg_label.pack(anchor="w", pady=(0, 8))

        tk.Label(right_panel, text="등록된 사람 리스트", font=("Sans", 10, "bold")).pack(anchor="w")

        list_frame = tk.Frame(right_panel)
        list_frame.pack(fill=tk.BOTH, expand=True, pady=(4, 6))

        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.face_listbox = tk.Listbox(
            list_frame,
            font=("Sans", 10),
            yscrollcommand=scrollbar.set,
            selectmode=tk.SINGLE,
        )
        self.face_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.face_listbox.bind("<<ListboxSelect>>", self._on_select_person)
        scrollbar.config(command=self.face_listbox.yview)

        self.thumb_label = tk.Label(right_panel, bg="#eeeeee", width=112, height=112)
        self.thumb_label.pack(pady=(0, 6))

        self.del_btn = tk.Button(
            right_panel,
            text="선택 삭제",
            command=self.delete_selected_face,
            bg="#6c757d",
            fg="white",
            activebackground="#545b62",
            activeforeground="white",
            font=("Sans", 9, "bold"),
            pady=4,
        )
        self.del_btn.pack(fill=tk.X)

        # --- 하단 제어 바 (좌측 영역) ---
        left_panel = tk.Frame(root)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        ctrl_frame = tk.Frame(left_panel)
        ctrl_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(0, 10))

        self.status_label = tk.Label(
            ctrl_frame,
            text="NPU 초기화 중...",
            anchor="w",
            font=("Sans", 10),
        )
        self.status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.ai_btn = tk.Button(
            ctrl_frame,
            text="AI: ON",
            command=self.toggle_ai,
            bg="#5cb85c",
            fg="white",
            activebackground="#449d44",
            activeforeground="white",
            font=("Sans", 10, "bold"),
            padx=12,
            pady=6,
        )
        self.ai_btn.pack(side=tk.RIGHT, padx=(6, 0))

        self.quit_btn = tk.Button(
            ctrl_frame,
            text="종료 (Quit)",
            command=self.quit_app,
            bg="#d9534f",
            fg="white",
            activebackground="#c9302c",
            activeforeground="white",
            font=("Sans", 10, "bold"),
            padx=14,
            pady=6,
        )
        self.quit_btn.pack(side=tk.RIGHT, padx=(6, 0))

        self.video_canvas = tk.Canvas(left_panel, bg="black", highlightthickness=0)
        self.video_canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=(10, 6))
        self.video_canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas_img_id = None

        self._refresh_listbox()

        gst_cmd = [
            "gst-launch-1.0",
            "-q",
            "v4l2src", f"device={DEVICE}",
            "!", f"image/jpeg,width={WIDTH},height={HEIGHT},framerate={FPS}/1",
            "!", "jpegdec",
            "!", "videoconvert",
            "!", f"video/x-raw,format=RGB,width={WIDTH},height={HEIGHT}",
            "!", "fdsink", "fd=1",
        ]
        self.proc = subprocess.Popen(
            gst_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=FRAME_BYTES * 2,
        )

        threading.Thread(target=self._read_frames, daemon=True).start()
        threading.Thread(target=self._npu_worker, daemon=True).start()
        self.root.after(15, self._update_ui)

    def _load_faces_db(self) -> dict[str, list[float]]:
        if not os.path.exists(FACES_DB_PATH):
            return {}
        try:
            with open(FACES_DB_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {str(k): [float(x) for x in v] for k, v in data.items()}
        except Exception:
            return {}

    def _save_faces_db(self):
        with open(FACES_DB_PATH, "w", encoding="utf-8") as f:
            json.dump(self.faces_db, f, ensure_ascii=False)

    def _refresh_listbox(self):
        self.face_listbox.delete(0, tk.END)
        with self.db_lock:
            names = sorted(self.faces_db.keys())
        for name in names:
            self.face_listbox.insert(tk.END, name)

    def _on_select_person(self, _event=None):
        sel = self.face_listbox.curselection()
        if not sel:
            return
        name = self.face_listbox.get(sel[0])
        thumb_path = os.path.join(FACES_THUMB_DIR, f"{name}.jpg")
        if os.path.exists(thumb_path):
            try:
                im = Image.open(thumb_path).resize((112, 112), Image.Resampling.BILINEAR)
                self.thumb_photo = ImageTk.PhotoImage(image=im)
                self.thumb_label.configure(image=self.thumb_photo, text="")
                return
            except Exception:
                pass
        self.thumb_photo = None
        self.thumb_label.configure(image="", text="미리보기 없음")

    def register_current_face(self):
        name = self.name_var.get().strip()
        if not name:
            self.reg_msg_label.configure(text="등록할 이름을 입력하세요.", fg="#cf222e")
            return

        with self.frame_lock:
            raw = self.latest_frame or self.ai_input_frame
        with self.det_lock:
            faces = list(self.latest_faces)

        if raw is None or not faces:
            self.reg_msg_label.configure(
                text="감지된 얼굴이 없습니다. 카메라 정면을 봐주세요.",
                fg="#cf222e",
            )
            return

        # 가장 큰 얼굴 선택
        primary_face = max(faces, key=lambda f: f["bbox"][2] * f["bbox"][3])
        img = Image.frombytes("RGB", (WIDTH, HEIGHT), raw)
        face_crop = crop_face(img, primary_face["bbox"])

        self.reg_msg_label.configure(text=f"'{name}' 특징 추출 중...", fg="#1f6feb")
        self.root.update_idletasks()

        def _worker():
            with self.npu_lock:
                emb = extract_face_embedding(face_crop)
            if emb is None:
                self.root.after(
                    0,
                    lambda: self.reg_msg_label.configure(text="얼굴 특징 추출 실패", fg="#cf222e"),
                )
                return

            os.makedirs(FACES_THUMB_DIR, exist_ok=True)
            thumb_path = os.path.join(FACES_THUMB_DIR, f"{name}.jpg")
            face_crop.resize((112, 112), Image.Resampling.BILINEAR).save(thumb_path, quality=90)

            with self.db_lock:
                self.faces_db[name] = emb
                self._save_faces_db()

            def _done():
                self._refresh_listbox()
                self.name_var.set("")
                self.reg_msg_label.configure(text=f"'{name}' 등록 완료!", fg="#2ea043")
                im = Image.open(thumb_path)
                self.thumb_photo = ImageTk.PhotoImage(image=im)
                self.thumb_label.configure(image=self.thumb_photo, text="")

            self.root.after(0, _done)

        threading.Thread(target=_worker, daemon=True).start()

    def delete_selected_face(self):
        sel = self.face_listbox.curselection()
        if not sel:
            self.reg_msg_label.configure(text="삭제할 사람을 선택하세요.", fg="#cf222e")
            return
        name = self.face_listbox.get(sel[0])
        with self.db_lock:
            self.faces_db.pop(name, None)
            self._save_faces_db()
        thumb_path = os.path.join(FACES_THUMB_DIR, f"{name}.jpg")
        if os.path.exists(thumb_path):
            try:
                os.remove(thumb_path)
            except OSError:
                pass
        self._refresh_listbox()
        self.thumb_photo = None
        self.thumb_label.configure(image="", text="")
        self.reg_msg_label.configure(text=f"'{name}' 삭제 완료", fg="#555555")

    def _on_canvas_resize(self, event):
        if event.width > 10 and event.height > 10:
            self.view_w = event.width
            self.view_h = event.height

    def toggle_ai(self):
        self.ai_enabled = not self.ai_enabled
        if self.ai_enabled:
            self.ai_btn.configure(text="AI: ON", bg="#5cb85c", activebackground="#449d44")
        else:
            self.ai_btn.configure(text="AI: OFF", bg="#777777", activebackground="#555555")
            with self.det_lock:
                self.latest_detections = []
                self.latest_faces = []

    def _read_frames(self):
        stdout = self.proc.stdout
        while self.running and stdout is not None:
            buf = bytearray()
            while len(buf) < FRAME_BYTES and self.running:
                chunk = stdout.read(FRAME_BYTES - len(buf))
                if not chunk:
                    self.running = False
                    return
                buf.extend(chunk)
            if len(buf) == FRAME_BYTES:
                raw = bytes(buf)
                with self.frame_lock:
                    self.latest_frame = raw
                    self.ai_input_frame = raw

    def _npu_worker(self):
        while self.running:
            if not self.ai_enabled:
                time.sleep(0.05)
                continue

            raw = None
            with self.frame_lock:
                if self.ai_input_frame is not None:
                    raw = self.ai_input_frame
                    self.ai_input_frame = None

            if raw is None:
                time.sleep(0.01)
                continue

            try:
                img = Image.frombytes("RGB", (WIDTH, HEIGHT), raw)
                img.save(TMP_FRAME_PATH, format="JPEG", quality=85)

                t0 = time.time()
                with self.npu_lock:
                    od_items = run_synap_od(MODEL_PATH, TMP_FRAME_PATH, CONF_THRESH)
                    face_items = run_synap_od(FACE_MODEL_PATH, TMP_FRAME_PATH, FACE_CONF_THRESH)

                with self.db_lock:
                    db_snapshot = dict(self.faces_db)

                dets = []
                for item in od_items:
                    conf = float(item.get("confidence", 0.0))
                    if conf < CONF_THRESH:
                        continue
                    c_idx = int(item.get("class_index", -1))
                    label = self.labels[c_idx] if 0 <= c_idx < len(self.labels) else f"class_{c_idx}"
                    bb = item["bounding_box"]
                    dets.append({
                        "label": label,
                        "confidence": conf,
                        "bbox": (
                            bb["origin"]["x"],
                            bb["origin"]["y"],
                            bb["size"]["x"],
                            bb["size"]["y"],
                        ),
                    })

                faces = []
                for item in face_items:
                    conf = float(item.get("confidence", 0.0))
                    if conf < FACE_CONF_THRESH:
                        continue
                    bb = item["bounding_box"]
                    bbox = (
                        bb["origin"]["x"],
                        bb["origin"]["y"],
                        bb["size"]["x"],
                        bb["size"]["y"],
                    )
                    pts = [
                        (p["x"], p["y"])
                        for p in item.get("landmarks", {}).get("points", [])
                    ]

                    matched_name = None
                    matched_score = 0.0
                    if db_snapshot:
                        face_crop = crop_face(img, bbox)
                        with self.npu_lock:
                            emb = extract_face_embedding(face_crop)
                        if emb is not None:
                            for reg_name, reg_emb in db_snapshot.items():
                                sim = cosine_sim(emb, reg_emb)
                                if sim > matched_score:
                                    matched_score = sim
                                    if sim >= FACE_MATCH_THRESH:
                                        matched_name = reg_name

                    faces.append({
                        "confidence": conf,
                        "bbox": bbox,
                        "landmarks": pts,
                        "name": matched_name,
                        "match_score": matched_score,
                    })

                elapsed_ms = (time.time() - t0) * 1000.0
                with self.det_lock:
                    self.latest_detections = dets
                    self.latest_faces = faces
                    self.last_npu_ms = elapsed_ms
            except Exception:
                time.sleep(0.05)

    def _update_ui(self):
        if not self.running:
            return

        frame_data = None
        with self.frame_lock:
            if self.latest_frame is not None:
                frame_data = self.latest_frame
                self.latest_frame = None

        if frame_data is not None:
            img = Image.frombytes("RGB", (WIDTH, HEIGHT), frame_data)
            with self.det_lock:
                dets = list(self.latest_detections)
                faces = list(self.latest_faces)
                npu_ms = self.last_npu_ms

            if self.ai_enabled and (dets or faces):
                draw = ImageDraw.Draw(img)
                for d in dets:
                    x, y, w, h = d["bbox"]
                    label = d["label"]
                    conf = d["confidence"]
                    color = "#00FF00" if label == "person" else "#FF9900"
                    draw.rectangle([x, y, x + w, y + h], outline=color, width=3)
                    text = f"{label} {conf:.2f}"
                    ty = max(0, y - 14)
                    draw.rectangle([x, ty, x + len(text) * 6 + 6, ty + 13], fill=color)
                    draw.text((x + 3, ty + 1), text, fill="black", font=self.font)

                for f in faces:
                    x, y, w, h = f["bbox"]
                    name = f.get("name")
                    if name:
                        color = "#00FF88"
                        text = f"{name} ({f['match_score']:.2f})"
                    else:
                        color = "#00FFFF"
                        text = f"Unknown ({f['confidence']:.2f})"
                    draw.rectangle([x, y, x + w, y + h], outline=color, width=3)
                    ty = max(0, y - 14)
                    draw.rectangle([x, ty, x + len(text) * 6 + 6, ty + 13], fill=color)
                    draw.text((x + 3, ty + 1), text, fill="black", font=self.font)
                    for lx, ly in f["landmarks"]:
                        draw.ellipse([lx - 2, ly - 2, lx + 2, ly + 2], fill="#FFFF00", outline=color)

            if self.ai_enabled:
                people_cnt = sum(1 for d in dets if d["label"] == "person")
                face_cnt = len(faces)
                rec_names = [f["name"] for f in faces if f.get("name")]
                rec_str = f" ({', '.join(rec_names)})" if rec_names else ""
                other_cnt = sum(1 for d in dets if d["label"] != "person")
                self.status_label.configure(
                    text=f"NPU: {npu_ms:.0f}ms | 사람: {people_cnt} | 얼굴: {face_cnt}{rec_str} | 사물: {other_cnt}"
                )
            else:
                self.status_label.configure(text=f"AI 일시정지 | 장치: {DEVICE}")

            cw, ch = self.view_w, self.view_h
            if cw != WIDTH or ch != HEIGHT:
                img = ImageOps.contain(img, (cw, ch), method=Image.Resampling.BILINEAR)

            self.photo = ImageTk.PhotoImage(image=img)
            if self.canvas_img_id is None:
                self.canvas_img_id = self.video_canvas.create_image(
                    cw // 2, ch // 2, image=self.photo, anchor=tk.CENTER
                )
            else:
                self.video_canvas.coords(self.canvas_img_id, cw // 2, ch // 2)
                self.video_canvas.itemconfigure(self.canvas_img_id, image=self.photo)

        self.root.after(15, self._update_ui)

    def quit_app(self):
        if not self.running:
            return
        self.running = False
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        for p in (TMP_FRAME_PATH, TMP_FACE_CROP):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
        self.root.destroy()


def main():
    if "DISPLAY" not in os.environ:
        os.environ["DISPLAY"] = ":0"
    if "XAUTHORITY" not in os.environ:
        os.environ["XAUTHORITY"] = "/home/debian/.Xauthority"

    root = tk.Tk()
    CameraNPUWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
