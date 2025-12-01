import cv2
import numpy as np
from PIL import Image, ImageTk
import math, time
from scipy.optimize import linear_sum_assignment
import sys, os
try:
    # Avoid hard-failing at import time if torch/YOLO is not available.
    # The UI will attempt to load the detector later and report a clear error.
    from ultralytics import YOLO  # type: ignore
except Exception:
    YOLO = None  # Loaded lazily by the main app
from tkinter import messagebox
from crop_and_embed import get_embedding, _clip_emb, _dinov2_emb, find_topk_labels, invalidate_faiss_index, _ensure_clip
from save_embedding_to_local_db import Save_embedding_to_db
import queue
import threading
import yaml

_frame_queue = queue.Queue(maxsize=1)

if getattr(sys, 'frozen', False):
    base_dir = os.path.dirname(sys.executable)
else:
    base_dir = os.path.dirname(os.path.abspath(__file__))

def _has_cuda():
    try:
        import torch  # type: ignore
        return hasattr(torch, "cuda") and torch.cuda.is_available()
    except Exception:
        return False

def _load_cfg(config_path=None):
    cfg = {
        "detector": {"imgsz": 384, "conf": 0.45, "iou": 0.35},
        "capture": {"padding_percent": 0.30},
        "realtime": {
            "embed_every_n_frames": 3,
            "confirm_band": [0.70, 0.85],
            "tracker_min_hits": 2,
        },
        "ensemble": {
            "weights": {"dinov2": 1.0, "clip": 1.0},
            "mode": "confirm",
        },
        "retrieval": {
            "clip_threshold": 0.85,
            "combo_threshold": 0.82,
            "top_k": 3,
        },
        "camera_orientation": {},
        "viewer": {"fit_mode": "cover"}
    }
    try:
        # Prefer explicit path; otherwise try self_training_config.yaml then config.yaml
        path_candidates = []
        if config_path is not None:
            path_candidates.append(config_path)
        path_candidates.append(os.path.join(base_dir, "self_training_config.yaml"))
        path_candidates.append(os.path.join(base_dir, "config.yaml"))
        y = {}
        for p in path_candidates:
            try:
                with open(p, "r") as f:
                    y = yaml.safe_load(f) or {}
                    break
            except FileNotFoundError:
                continue
        for k, v in y.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update({kk: vv for kk, vv in v.items() if vv is not None})
            else:
                cfg[k] = v
    except Exception:
        pass
    return cfg

class Track:
    def __init__(self, track_id, bbox, motion_threshold=10):
        self.id = track_id
        self.bbox = bbox
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.just_started = True
        self.label = None
        self.score = 0.0
        self.source = None
        self.is_locked = False
        self.last_center = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
        self.motion_threshold = motion_threshold
        self.still_frames = 0

class Tracker:
    def __init__(self, iou_threshold=0.3, max_age=15):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.tracks = []
        self.next_id = 1

    def update(self, detections):
        if not self.tracks:
            self.tracks = [Track(i, det) for i, det in enumerate(detections)]
            self.next_id = len(detections)
            return self.tracks

        if len(detections) == 0:
            for track in self.tracks:
                track.time_since_update += 1
            self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
            return []

        track_bbs = np.array([t.bbox for t in self.tracks])
        det_bbs = np.array(detections)
        iou_matrix = self._iou_batch(det_bbs, track_bbs)
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)

        matched_indices = []
        unmatched_detections = list(range(len(detections)))
        unmatched_tracks = list(range(len(self.tracks)))

        for r, c in zip(row_ind, col_ind):
            if iou_matrix[r, c] >= self.iou_threshold:
                self.tracks[c].bbox = detections[r]
                self.tracks[c].hits += 1
                self.tracks[c].time_since_update = 0
                self.tracks[c].just_started = False
               
                new_center = ((detections[r][0] + detections[r][2]) // 2, (detections[r][1] + detections[r][3]) // 2)
                dist = math.hypot(new_center[0] - self.tracks[c].last_center[0], new_center[1] - self.tracks[c].last_center[1])
                if dist > self.tracks[c].motion_threshold:
                    self.tracks[c].is_locked = False
                    self.tracks[c].still_frames = 0
                else:
                    self.tracks[c].still_frames = min(self.tracks[c].still_frames + 1, 1000)
                # Always update last_center after motion check
                self.tracks[c].last_center = new_center
                matched_indices.append(self.tracks[c])
                
                if r in unmatched_detections:
                    unmatched_detections.remove(r)
                if c in unmatched_tracks:
                    unmatched_tracks.remove(c)

       
        for i in unmatched_detections:
            track = Track(self.next_id, detections[i])
            self.tracks.append(track)
            self.next_id += 1

        
        for i in unmatched_tracks:
            # Mark unmatched tracks as stale immediately so UI stops drawing them
            self.tracks[i].time_since_update += 1
            self.tracks[i].is_locked = False
            self.tracks[i].label = None
            self.tracks[i].still_frames = 0

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        return self.tracks

    def _iou_batch(self, bb_test, bb_gt):
        bb_gt = np.expand_dims(bb_gt, 0)
        bb_test = np.expand_dims(bb_test, 1)
        xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
        yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
        xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
        yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])
        w = np.maximum(0., xx2 - xx1)
        h = np.maximum(0., yy2 - yy1)
        wh = w * h
        o = wh / ((bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
                  + (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1]) - wh + 1e-7)
        return o

class ThreeCameraViewer:
    def __init__(self, root, labels, cam_ids = (0,1,2), frame_size = (200,300), yolo=None, rois=None, config=None, config_path=None):
        assert len(labels) == 3, "Three labels required for three camera feeds."
        self.root = root
        self.labels = labels
        self.camera_ids = cam_ids
        self.frame_width, self.frame_height = frame_size
        self.rois = rois if rois is not None else {}
        self.caps = [None]*3
        # Allow passing a config dict from the main app; otherwise fall back to loading from YAML
        self._CFG = config if isinstance(config, dict) else _load_cfg(config_path)
        self._imgs_refs = [None]*3
        self.running = False
        self.yolo_model = yolo 
        self.yolo_inference_interval = 3
        self._tick_no = 0
        self.overlay_message = ""
        self.on_guided_step = None
        self.last_accept = [{"bbox": None, "crop": None} for _ in range(3)]
        self._ui_fps = 15
        self._stop_ev = threading.Event()
        self._worker = None
        det_cfg = self._CFG.get("detector", {}) or {}
        self.det_imgsz = int(det_cfg.get("imgsz", 384))
        self.det_conf  = float(det_cfg.get("conf", 0.45))
        self.det_iou   = float(det_cfg.get("iou", 0.35))
        # Device and half precision
        self.det_device = str(det_cfg.get("device", "cuda" if _has_cuda() else "cpu"))
        self._use_half = (self.det_device.lower() == "cuda")
        self.pad_pct   = float(self._CFG["capture"]["padding_percent"])
        self.cam_orient_cfg = self._CFG.get("camera_orientation", {})

  
        self.rt_cfg = self._CFG.get("realtime", {}) or {}
        self.ensemble_cfg = self._CFG["ensemble"]
        self.retrieval_cfg = self._CFG["retrieval"]
        tracker_iou = float(self.rt_cfg.get("tracker_iou_threshold", 0.3)) if isinstance(self.rt_cfg, dict) else self.det_iou
        tracker_max_age = int(self.rt_cfg.get("tracker_max_age", 5)) if isinstance(self.rt_cfg, dict) else 5
        self.detector_interval = int(self.rt_cfg.get("detector_interval", 3)) if isinstance(self.rt_cfg, dict) else 3
        self._label_stick_frames = int(self.rt_cfg.get("label_stick_frames", 6)) if isinstance(self.rt_cfg, dict) else 6
        self.trackers = [Tracker(iou_threshold=tracker_iou, max_age=tracker_max_age) for _ in range(3)]

        
        self.faiss_clip = None
        self.faiss_combo = None
        self._faiss_needs_reload = True

        self.drawing_roi = False
        self.roi_start_pt = None
        self.roi_end_pt = None
        self.on_roi_set = None
        self.drawing_roi_for_cam_idx = -1
        self.is_interactive_roi_mode = False
        self.roi_click_points = []

        self.guide = {
            "active": False, "positions": 12, "step": 0,
            "angle_step": 30, "blink_on": True, "blink_ms": 400,
            "last_blink_ts": 0.0, "target_radius": 60,
            "center_tol": 50, "stable_req": 8, "predict_stride": 4,
            "auto": True, "auto_delay_ms": 1500, "last_capture_ts": 0.0,
            "flash_until": 0.0
        }
        self.guide.update({
            "mode": "arc",          
            "targets": None,       
            "seq": None,            
            "seq_i": 0,        
            "per_corner_rot": 3,    
            "angle_step": 360//3,   
           
            "tol": 50,              
        })
        
        self.cam_state = [{"last_xy": None, "stable": 0, "bbox": None} for _ in self.caps]
        self.placeholder_image = np.zeros((self.frame_height, self.frame_width, 3), dtype=np.uint8)
        self.model_loading_image = self.placeholder_image.copy()

        self._last_live = [self.placeholder_image.copy() for _ in range(3)]
        self._last_annot = [None for _ in range(3)]
        text = "Camera not Working"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.7
        thickness = 2
        self._last_live_raw = [None for _ in range(3)]

        # Get text size
        (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)

        # Calculate centered position
        x = (self.frame_width - text_w) // 2
        y = (self.frame_height + text_h) // 2   
        cv2.putText(self.placeholder_image, text, (x, y), font, scale, (255, 0, 0), thickness, cv2.LINE_AA)


        text = "Model Loading..."
        (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
        x = (self.frame_width - text_w) // 2
        y = (self.frame_height + text_h) // 2
        cv2.putText(self.model_loading_image, text, (x, y), font, scale, (255, 255, 0), thickness, cv2.LINE_AA)



    def _corner_targets(self, w, h, pad_ratio=0.30):
        pad = int(min(w, h) * pad_ratio)
        return [
            (pad, pad),               # top-left
            (w - pad, pad),           # top-right
            (w - pad, h - pad),       # bottom-right
            (pad, h - pad),           # bottom-left
            (w // 2, h // 2),         # center
        ]
    
    def _hist_diff(self, imgA, imgB):
        """Bhattacharyya distance in HSV(H,S), 0=same, 1=different."""
        # Accept either an image array or a tuple like (image, info)
        if isinstance(imgA, (tuple, list)):
            try:
                imgA = imgA[0]
            except Exception:
                pass
        if isinstance(imgB, (tuple, list)):
            try:
                imgB = imgB[0]
            except Exception:
                pass
        if imgA is None or imgB is None:
            return 1.0
        A = cv2.cvtColor(imgA, cv2.COLOR_BGR2HSV)
        B = cv2.cvtColor(imgB, cv2.COLOR_BGR2HSV)
        hA = cv2.calcHist([A], [0,1], None, [30,32], [0,180, 0,256]); cv2.normalize(hA, hA)
        hB = cv2.calcHist([B], [0,1], None, [30,32], [0,180, 0,256]); cv2.normalize(hB, hB)
        return cv2.compareHist(hA, hB, cv2.HISTCMP_BHATTACHARYYA)
    
    def start_corner_guided(self, per_corner_rot=3, include_center=True, auto=True):
        self.guide["mode"] = "corners"
        self.guide["per_corner_rot"] = max(1, int(per_corner_rot))
        self.guide["angle_step"] = int(round(360 / self.guide["per_corner_rot"]))
        self.guide["auto"] = bool(auto)
        self.guide["last_capture_ts"] = 0.0
        self.guide["flash_until"] = 0.0
        self.guide["blink_on"] = True
        self.guide["last_blink_ts"] = 0.0

        w, h = self.frame_width, self.frame_height
        targets = self._corner_targets(w, h)
        if not include_center:
            targets = targets[:4]
        self.guide["targets"] = targets

        seq = []
        for ti in range(len(targets)):
            for rk in range(self.guide["per_corner_rot"]):
                seq.append((ti, rk))
        self.guide["seq"] = seq
        self.guide["seq_i"] = 0
        self.guide["active"] = True

        # reset stability per cam
        for s in self.cam_state:
            s["last_xy"], s["stable"], s["bbox"] = None, 0, None

    def start_coverage_guided(self, yaw_steps=8, diag_per_corner=2, include_center=True, auto=True):
        w, h = self.frame_width, self.frame_height
        targets = self._corner_targets(w, h)  # TL, TR, BR, BL, Center
        seq = []

        # Upright center yaw sweep - FRONT
        if include_center:
            front_steps = yaw_steps // 2
            for k in range(front_steps):
                seq.append({"target": "center", "action": "yaw_front", "rot_k": k, "yaw_steps": front_steps})

        # Add diagonal views for the front
        for k in range(diag_per_corner):
            seq.append({"target": "center", "action": "diag_front", "rot_k": k, "of": diag_per_corner})

        # Add a step to flip the product
        seq.append({"target": "center", "action": "flip_over"})

        # BACK
        if include_center:
            front_steps = yaw_steps // 2
            back_steps = yaw_steps - front_steps
            for k in range(back_steps): 
                seq.append({"target": "center", "action": "yaw_back", "rot_k": k, "yaw_steps": back_steps})

        # Add diagonal views for the back
        for k in range(diag_per_corner):
            seq.append({"target": "center", "action": "diag_back", "rot_k": k, "of": diag_per_corner})

        # Top and bottom 
        if include_center:
            seq.append({"target": "center", "action": "tilt_up"})
            seq.append({"target": "center", "action": "tilt_down"})

        # Corners
        
        for corner_idx in range(4):
         
            for k in range(yaw_steps):
                seq.append({"target": corner_idx, "action": "yaw_corner", "rot_k": k, "yaw_steps": yaw_steps})
          
            for k in range(diag_per_corner):
                seq.append({"target": corner_idx, "action": "diag", "rot_k": k, "of": diag_per_corner})
            seq.append({"target": corner_idx, "action": "tilt_up"})
            seq.append({"target": corner_idx, "action": "tilt_down"})

       
        self.guide.update({
            "mode": "program",
            "program": seq,
            "prog_i": 0,
            "active": True,
            "auto": bool(auto),
            "last_capture_ts": 0.0,
            "flash_until": 0.0,
            "blink_on": True,
            "last_blink_ts": 0.0,
            "tol": 50,             
            "stable_req": 6,       # frames of stability
            "auto_delay_ms": 1500, # min time between captures
            "min_novelty": 0.15,   
        })
        # reset cam stability
        for s in self.cam_state:
            s["last_xy"], s["stable"], s["bbox"] = None, 0, None

    def _detect_for_overlay(self, frame_bgr, target_xy=None, tol=50):
        if self.yolo_model is None:
            return None
        rs = self.yolo_model(
            frame_bgr,
            imgsz=self.det_imgsz,
            conf=self.det_conf,
            iou=self.det_iou,
            device=self.det_device,
            verbose=False,
        )

        tx, ty = target_xy if target_xy else (self.frame_width//2, self.frame_height//2)
        best_box = None
        best_d2 = 1e18
        for r in rs:
            if getattr(r, "boxes", None) is None or r.boxes.xyxy is None:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy().astype(int)
            for (x1,y1,x2,y2) in xyxy:
                bx, by = (x1+x2)//2, (y1+y2)//2
                d2 = (bx-tx)*(bx-tx) + (by-ty)*(by-ty)
                if d2 < best_d2 and abs(bx-tx) <= tol and abs(by-ty) <= tol:
                    best_d2 = d2
                    best_box = (x1,y1,x2,y2)
        return best_box

    def open_cameras(self):
        """Open cameras asynchronously to avoid blocking the UI.
        Each camera is attempted across platform-preferred backends with a short timeout.
        """
        if sys.platform.startswith("win"):
            backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY]
        elif sys.platform == "darwin":
            backends = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
        else:
            backends = [cv2.CAP_V4L2, cv2.CAP_ANY]

        self.caps = [None] * len(self.labels)

        timeout_ms = int((self._CFG.get("realtime", {}) or {}).get("camera_open_timeout_ms", 2000))

        def _open_single(i, cam_id):
            cap = None
            for b in backends:
                try:
                    c = cv2.VideoCapture(cam_id, b)
                except Exception:
                    continue
                if not c.isOpened():
                    try: c.release()
                    except Exception: pass
                    continue

                # Prefer a fast startup resolution; upscale later if needed
                try:
                    c.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                except Exception:
                    pass
                try: c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception: pass
                try: c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                except Exception: pass

                # Try to grab a frame with a short budget
                start = time.time()
                ok, frm = False, None
                while (time.time() - start) * 1000.0 < timeout_ms:
                    ok, frm = c.read()
                    if ok and frm is not None:
                        break
                    time.sleep(0.02)

                if ok and frm is not None:
                    cap = c
                    break
                try: c.release()
                except Exception: pass

            self.caps[i] = cap
            print(f"[cam {i}] id={cam_id} -> {'OPEN' if (cap and cap.isOpened()) else 'FAILED'}")

        # Kick off non-blocking opens
        self.set_overlay_message("Camera loading...")
        for i, cam_id in enumerate(self.camera_ids):
            t = threading.Thread(target=_open_single, args=(i, cam_id), daemon=True)
            t.start()

        # Status updater: show how many opened; clear when any are open
        def _poll_open_status():
            opened = sum(1 for c in self.caps if c and c.isOpened())
            total = len(self.caps)
            if opened >= 1:
                self.set_overlay_message("")
                return
            # keep user informed during startup
            self.set_overlay_message(f"Camera loading... {opened}/{total}")
            self.root.after(300, _poll_open_status)
        try:
            self.root.after(300, _poll_open_status)
        except Exception:
            pass

        # Do not block UI here; worker loop will draw placeholders until cams are ready

    def set_yolo_model(self, model):
        """Method to set the YOLO model after it has been loaded."""
        self.yolo_model = model

    def pump_ui(self):
        if not self.running:
            return
        try:
            frames = _frame_queue.get_nowait()
            for i, frame in enumerate(frames):
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                imgtk = ImageTk.PhotoImage(Image.fromarray(frame_rgb))
                self._imgs_refs[i] = imgtk
                self.labels[i].configure(image=imgtk)
                self.labels[i].image = imgtk
        except queue.Empty:
            pass
        # schedule next tick
        self.root.after(int(1000 / self._ui_fps), self.pump_ui)

    def _worker_loop(self, interval_ms):
        interval_s = max(0.0, float(interval_ms) / 1000.0)
        while self.running and not self._stop_ev.is_set():
            t0 = time.time()
            frames_to_show = self._do_tick_work(interval_ms)
            while not _frame_queue.empty():
                try:
                    _frame_queue.get_nowait()
                except Exception:
                    break
            _frame_queue.put(frames_to_show)
            # Pace the worker to avoid busy-spinning CPU
            dt = time.time() - t0
            sleep_for = max(0.0, interval_s - dt)
            if sleep_for > 0:
                time.sleep(sleep_for)

    def start(self, interval_ms=50):
        if self.running:
            return
        self.open_cameras()
        self.running = True
        self._stop_ev.clear()
        self._worker = threading.Thread(target=self._worker_loop, args=(interval_ms,), daemon=True)
        self._worker.start()
        self.root.after(0, self.pump_ui)
    
    def set_overlay_message(self, msg: str): self.overlay_message = msg or ""
    def set_on_guided_step(self, cb): self.on_guided_step = cb

    def open_count(self):
        try:
            return sum(1 for c in self.caps if c and c.isOpened())
        except Exception:
            return 0

    def live_ready_count(self):
        try:
            return sum(1 for f in self._last_live_raw if f is not None)
        except Exception:
            return 0

    def ready_for_roi(self):
        """True when we have live frames for all currently opened cameras (at least one).
        This avoids prompting for ROI while the canvas still shows the loading placeholder.
        """
        opened = max(1, self.open_count())
        return self.live_ready_count() >= opened

    def start_guided(self, positions=12, auto=True):
        self.guide.update({
            "active": True, "positions": max(1, int(positions)),
            "step": 0, "angle_step": int(round(360 / max(1, int(positions)))),
            "auto": bool(auto), "last_capture_ts": 0.0, "flash_until": 0.0
        })
        for s in self.cam_state:
            s["last_xy"], s["stable"], s["bbox"] = None, 0, None

    def stop_guided(self):
        self.guide["active"] = False
        self.set_overlay_message("")

    def enable_roi_drawing(self, cam_index, on_roi_set_callback):
        """Interactive ROI mode: click 4 corners, press Enter to apply.
        Draws the polygon live; computes a bounding box in raw image coordinates.
        """
        if not (0 <= cam_index < len(self.labels)):
            return
        self.is_interactive_roi_mode = True
        self.drawing_roi_for_cam_idx = cam_index
        self.on_roi_set = on_roi_set_callback
        self.roi_click_points = []
        roi_cam_label = self.labels[cam_index]
        # Clean old bindings if any
        try:
            roi_cam_label.unbind("<ButtonPress-1>")
            roi_cam_label.unbind("<B1-Motion>")
            roi_cam_label.unbind("<ButtonRelease-1>")
        except Exception:
            pass
        roi_cam_label.bind("<Button-1>", self._on_roi_click)
        self.root.bind("<Return>", self._on_roi_confirm)
        self.root.bind("<Escape>", self._on_roi_cancel)
        roi_cam_label.config(cursor="crosshair")

    def _on_roi_click(self, event):
        if not self.is_interactive_roi_mode:
            return
        self.roi_click_points.append((event.x, event.y))
        if len(self.roi_click_points) > 4:
            self.roi_click_points = self.roi_click_points[-4:]

    def _on_roi_cancel(self, _evt=None):
        try:
            self.root.unbind("<Return>")
            self.root.unbind("<Escape>")
        except Exception:
            pass
        try:
            idx = self.drawing_roi_for_cam_idx
            if 0 <= idx < len(self.labels):
                self.labels[idx].unbind("<Button-1>")
                self.labels[idx].config(cursor="")
        except Exception:
            pass
        self.is_interactive_roi_mode = False
        self.drawing_roi_for_cam_idx = -1
        self.roi_click_points = []

    def _on_roi_confirm(self, _evt=None):
        if not self.is_interactive_roi_mode:
            return
        cam_idx = self.drawing_roi_for_cam_idx
        pts = self.roi_click_points
        if not pts or cam_idx < 0:
            self._on_roi_cancel()
            return
        raw = self._last_live_raw[cam_idx]
        if raw is None:
            self._on_roi_cancel(); return
        raw_h, raw_w = raw.shape[:2]
        # Map canvas points -> raw using contain inverse
        s = min(self.frame_width / max(1, raw_w), self.frame_height / max(1, raw_h))
        disp_w, disp_h = int(raw_w * s), int(raw_h * s)
        pad_x = max(0, (self.frame_width - disp_w) // 2)
        pad_y = max(0, (self.frame_height - disp_h) // 2)

        def inv(xd, yd):
            xr = int((xd - pad_x) / max(1e-6, s))
            yr = int((yd - pad_y) / max(1e-6, s))
            return max(0, min(raw_w - 1, xr)), max(0, min(raw_h - 1, yr))

        rx = []; ry = []
        for (xd, yd) in pts:
            xi, yi = inv(xd, yd)
            rx.append(xi); ry.append(yi)
        x1, x2 = min(rx), max(rx)
        y1, y2 = min(ry), max(ry)
        new_roi = (x1, y1, max(1, x2 - x1), max(1, y2 - y1))

        # Unbind and apply
        self._on_roi_cancel()
        if callable(self.on_roi_set):
            self.on_roi_set(cam_idx, new_roi)

    def draw_curved_arrow(self, frame, center, radius, start_angle, end_angle, color=(255, 255, 255), thickness=2):
        """Helper to draw a curved arrow."""
        cv2.ellipse(frame, center, (radius, radius), 0, start_angle, end_angle, color, thickness)
        
        # Arrow tip
        tip_angle_rad = math.radians(end_angle)
        p1 = (int(center[0] + radius * math.cos(tip_angle_rad)), int(center[1] + radius * math.sin(tip_angle_rad)))
        p2 = (int(p1[0] - 8 * math.cos(tip_angle_rad - math.pi / 6)), int(p1[1] - 8 * math.sin(tip_angle_rad - math.pi / 6)))
        p3 = (int(p1[0] - 8 * math.cos(tip_angle_rad + math.pi / 6)), int(p1[1] - 8 * math.sin(tip_angle_rad + math.pi / 6)))
        cv2.line(frame, p1, p2, color, thickness)
        cv2.line(frame, p1, p3, color, thickness)

    def _guided_overlay(self, frame, cam_idx):
        h, w = frame.shape[:2]
        now = time.time()

        # Primary Camera for Guidance 
       
        primary_cam_idx = 1
        if cam_idx != primary_cam_idx:
            return frame

        if now - self.guide["last_blink_ts"] > (self.guide["blink_ms"] / 1000.0):
            self.guide["blink_on"] = not self.guide["blink_on"]
            self.guide["last_blink_ts"] = now

        if self.guide.get("mode") == "program":
            prog = self.guide.get("program") or []
            i = self.guide.get("prog_i", 0)
            if not prog or i >= len(prog):
                return frame

            step = prog[i]
           
            if step["target"] == "center":
                tx, ty = w // 2, h // 2
                pos_name = "Center"
            else:
                targets = self.guide.get("targets") or self._corner_targets(w, h)
                tx, ty = targets[step["target"]]
                pos_names = ["Top-Left", "Top-Right", "Bottom-Right", "Bottom-Left"]
                pos_name = pos_names[step["target"]]

           
            action = step["action"]
            if action == "yaw_front":
                msg = f"FRONT: Rotate slowly (Step {step['rot_k']+1}/{step['yaw_steps']})"
            elif action == "flip_over":
                msg = "Turn BACK of the product"
            elif action == "yaw_back":
                msg = f"BACK: Rotate slowly (Step {step['rot_k']+1}/{step['yaw_steps']})"
            elif action == "diag":
                msg = f"Show a DIAGONAL view (Step {step['rot_k']+1}/{step['of']})"
            elif action == "diag_front":
                msg = f"FRONT: Place DIAGONAL view (Step {step['rot_k']+1}/{step['of']})"
            elif action == "diag_back":
                msg = f"BACK: Place DIAGONAL view (Step {step['rot_k']+1}/{step['of']})"
            elif action == "tilt_up":
                msg = "Place TOP of the product"
            elif action == "tilt_down":
                msg = "Place BOTTOM of the product"
            elif action == "yaw_corner":
                
                corner_names = ["Top-Left", "Top-Right", "Bottom-Right", "Bottom-Left"]
                corner_name = corner_names[step['target']]
                msg = f"{corner_name}: Rotate slowly (Step {step['rot_k']+1}/{step['yaw_steps']})"
            else:
                msg = f"{pos_name}"

            cv2.rectangle(frame, (5, 5), (w-5, 42), (0,0,0), -1)
            cv2.putText(frame, msg, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60,255,60), 2, cv2.LINE_AA)

            
            r_base = 50; r = r_base + (3 if self.guide["blink_on"] else 0)
            cv2.circle(frame, (tx,ty), r, (60,255,60), 2)

            
            if action in ["yaw_front", "yaw_back", "yaw_corner"]:
                a0 = ((step["rot_k"] * 360//step["yaw_steps"]) % 360); a1 = a0 + 60
                for ang in range(int(a0), int(a1), 5):
                    rad = math.radians(ang)
                    x1 = int(tx + (r_base+6)  * math.cos(rad)); y1 = int(ty + (r_base+6)  * math.sin(rad))
                    x2 = int(tx + (r_base+16) * math.cos(rad)); y2 = int(ty + (r_base+16) * math.sin(rad))
                    cv2.line(frame, (x1,y1), (x2,y2), (60,255,60), 2)
            elif action == "tilt_up":
                cv2.arrowedLine(frame, (tx, ty+70), (tx, ty-40), (60,255,60), 2, tipLength=0.4)
            elif action == "tilt_down":
                cv2.arrowedLine(frame, (tx, ty-70), (tx, ty+40), (60,255,60), 2, tipLength=0.4)
            elif action == "diag":
                cv2.arrowedLine(frame, (tx-40, ty-40), (tx+40, ty+40), (60,255,60), 2, tipLength=0.3)
                cv2.arrowedLine(frame, (tx+40, ty-40), (tx-40, ty+40), (60,255,60), 2, tipLength=0.3)
            elif action in ["diag_front", "diag_back"]:
                # Generic diagonal arrows for center position
                cv2.arrowedLine(frame, (tx-40, ty-40), (tx+40, ty+40), (60,255,60), 2, tipLength=0.3)
                cv2.arrowedLine(frame, (tx+40, ty-40), (tx-40, ty+40), (60,255,60), 2, tipLength=0.3)

          
            # Show the yellow progress circle only when the object is on target.
            st = self.cam_state[cam_idx]
            is_on_target = (st["bbox"] is not None and abs(((st["bbox"][0]+st["bbox"][2])//2)-tx) <= self.guide["tol"] and abs(((st["bbox"][1]+st["bbox"][3])//2)-ty) <= self.guide["tol"])
            
            if is_on_target and self.guide["stable_req"] > 0:
                prog = min(1.0, float(st["stable"]) / self.guide["stable_req"])
                cv2.ellipse(frame, (tx, ty), (r_base - 8, r_base - 8), 270, 0, 360 * prog, (255, 255, 0), 4)
        return frame

    def _current_target(self):
   
        if self.guide.get("mode") == "program":
            prog = self.guide.get("program") or []
            i = self.guide.get("prog_i", 0)
            if i < len(prog):
                step = prog[i]
                target_key = step.get("target")
                if target_key == "center":
                    return self.frame_width//2, self.frame_height//2, self.guide["tol"]
                elif isinstance(target_key, int):
                    tx, ty = self._corner_targets(self.frame_width, self.frame_height)[target_key]
                    return tx, ty, self.guide["tol"]
        elif self.guide.get("mode") == "corners" and self.guide.get("seq"):
            tidx, _rk = self.guide["seq"][self.guide["seq_i"]]
            tx, ty = self.guide["targets"][tidx]
            return tx, ty, self.guide["tol"]

      
        return self.frame_width//2, self.frame_height//2, self.guide.get("center_tol", 50)

    def _tick(self, interval_ms):
        """
        This method is deprecated and its logic has been moved to _do_tick_work,
        which runs in a separate thread. The main loop is now managed by _worker_loop
        and pump_ui. This function is kept to avoid breaking old call patterns if any exist,
        but it does nothing.
        """
        if not self.running:
            return
        

    def _do_tick_work(self, interval_ms):
      
        if self._faiss_needs_reload:
            
            invalidate_faiss_index() # Force a reload from DB
            print("[INFO] Reloading Faiss indices for real-time recognition...")
         
            self.faiss_clip = "placeholder"
            self.faiss_combo = "placeholder"
            self._faiss_needs_reload = False

        def crop_with_padding(frame, bbox):
            x1, y1, x2, y2 = [int(c) for c in bbox]
            return frame[y1:y2, x1:x2]

        def clip_embed(crop):
            return _clip_emb(crop)

        def combo_embed(crop):
            din_vec = _dinov2_emb(crop)
            clip_vec = _clip_emb(crop)
         
            combo = np.concatenate([din_vec, clip_vec], axis=0).astype(np.float32)
            return combo / (np.linalg.norm(combo) + 1e-12)

        def search_faiss(embedding, k, model_type="combo"):
           
            return find_topk_labels(embedding, k=k, model_type=model_type)

        def accept(track, label, score, source):
            track.label = label
            track.score = score
            track.source = source

        def uncertain(track):
            track.label = "uncertain"
            track.score = 0.0
            track.source = "margin_fail"

        def reject_or_mark_unknown(track):
            track.label = "unknown"
            track.score = 0.0
            track.source = "rejected"

        def draw_track(frame, track):
            if not track.label:
                return
            h_img, w_img = frame.shape[:2]
            x1, y1, x2, y2 = [int(c) for c in track.bbox]

            color_map = {"unknown": (0, 0, 255), "uncertain": (0, 255, 255)}  # Red, Yellow
            color = color_map.get(track.label, (0, 255, 0))

            # Clamp bbox to image bounds to avoid drawing outside
            x1 = max(0, min(w_img - 1, x1)); y1 = max(0, min(h_img - 1, y1))
            x2 = max(0, min(w_img - 1, x2)); y2 = max(0, min(h_img - 1, y2))
            if x2 <= x1 or y2 <= y1:
                return
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label_text = f"{track.label} ({track.score:.2f})"
            (w, h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

            # Place label inside the box (top-left), clamped to canvas
            bg_x1 = x1
            bg_y2 = y1 + h + 8
            if bg_y2 > y2:  # if not enough space at top, put at the bottom inside
                bg_y2 = y2
                bg_x1 = max(0, min(w_img - w - 6, x1))
            bg_x2 = min(w_img - 1, bg_x1 + w + 6)
            bg_y1 = max(0, bg_y2 - h - 8)

            cv2.rectangle(frame, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
            cv2.putText(frame, label_text, (bg_x1 + 3, bg_y2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


        frames_to_show = []
        self._tick_no += 1
        tx, ty, tol = self._current_target()

        for i, cap in enumerate(self.caps):
         
            if cap is None or not cap.isOpened():
                frame = np.zeros((self.frame_height, self.frame_width, 3), dtype=np.uint8)
            else:
                ok, frame = cap.read()
                if not ok or frame is None:
                    frame = self._last_live[i]
                else:
                    cam_id = self.camera_ids[i]
                    orient_cfg = (
                        self.cam_orient_cfg.get(cam_id) or
                        self.cam_orient_cfg.get(str(cam_id)) or
                        self.cam_orient_cfg.get(i) or
                        self.cam_orient_cfg.get(str(i)) or
                        {}
                    )
                    flip_code = orient_cfg.get("flip_code")
                    rotate_code_str = orient_cfg.get("rotate_code")

                    # Apply transformations to the original frame
                    if flip_code is not None:
                        frame = cv2.flip(frame, flip_code)
                    if rotate_code_str:
                        rotate_map = {
                            "ROTATE_90_CLOCKWISE": cv2.ROTATE_90_CLOCKWISE,
                            "ROTATE_90_COUNTERCLOCKWISE": cv2.ROTATE_90_COUNTERCLOCKWISE,
                            "ROTATE_180": cv2.ROTATE_180
                        }
                        cv2_rotate_code = rotate_map.get(rotate_code_str)
                        if cv2_rotate_code is not None:
                            frame = cv2.rotate(frame, cv2_rotate_code)
                    
                    # This oriented frame is the new "raw" source for captures
                    self._last_live_raw[i] = frame.copy()

                    display_frame = frame.copy() # Work on a copy for display
                    cam_roi = self.rois.get(i) if self.rois else None
                    if cam_roi:
                        try:
                            x, y, w, h = cam_roi
                            display_frame = display_frame[y:y+h, x:x+w]
                        except Exception as e:
                            print(f"[WARN] Failed to apply ROI {cam_roi} to cam {i}: {e}")

                    target_w, target_h = self.frame_width, self.frame_height
                    fit_mode = "contain" if self.is_interactive_roi_mode and self.drawing_roi_for_cam_idx == i else self._CFG.get("viewer", {}).get("fit_mode", "cover")
                    frame = self._fit_to_canvas(display_frame, target_w, target_h, mode=fit_mode)

                    self._last_live[i] = frame

            frame_to_show = frame

            if self.guide["active"]:
                frame_to_show = self._guided_overlay(frame_to_show.copy(), i)
            else:
                # Live Recognition and Tracking Logic 
                if not self.yolo_model:
                    frames_to_show.append(frame_to_show)
                    continue
                
                # --- New Detection Logic (runs on raw frame) ---
                raw_frame = self._last_live_raw[i]
                if raw_frame is None:
                    tracks = self.trackers[i].update([])
                else:
                    # 1. Determine source for detection (full raw frame or ROI)
                    detect_source = raw_frame
                    roi_offset_x, roi_offset_y = 0, 0
                    cam_roi = self.rois.get(i)
                    if cam_roi:
                        x, y, w, h = cam_roi
                        detect_source = raw_frame[y:y+h, x:x+w]
                        roi_offset_x, roi_offset_y = x, y

                    # 2. Run YOLO on the high-res source
                    results = self.yolo_model(
                        detect_source,
                        imgsz=self.det_imgsz,
                        conf=self.det_conf,
                        iou=self.det_iou,
                        device=self.det_device,
                        verbose=False,
                    )
                    
                    # 3. Map raw coordinates to display coordinates accounting for fit mode
                    raw_dets = results[0].boxes.xyxy.cpu().numpy() if results and results[0].boxes else []

                    source_h, source_w = detect_source.shape[:2]
                    display_h, display_w = frame_to_show.shape[:2]
                    fit_mode = (self._CFG.get("viewer", {}) or {}).get("fit_mode", "cover")

                    display_dets = []
                    if source_h <= 0 or source_w <= 0:
                        mapped = []
                    else:
                        if fit_mode == "cover":
                            scale = max(display_w / source_w, display_h / source_h)
                            final_w, final_h = int(source_w * scale), int(source_h * scale)
                            crop_x = max(0, (final_w - display_w) // 2)
                            crop_y = max(0, (final_h - display_h) // 2)
                            for x1, y1, x2, y2 in raw_dets:
                                disp_x1 = int(x1 * scale) - crop_x
                                disp_y1 = int(y1 * scale) - crop_y
                                disp_x2 = int(x2 * scale) - crop_x
                                disp_y2 = int(y2 * scale) - crop_y
                                expand = float((self.rt_cfg or {}).get('box_expand_ratio', 0.15))
                                bw = max(1, disp_x2 - disp_x1)
                                bh = max(1, disp_y2 - disp_y1)
                                dx = int(bw * expand)
                                dy = int(bh * expand)
                                disp_x1 -= dx; disp_y1 -= dy; disp_x2 += dx; disp_y2 += dy
                                disp_x1 = max(0, min(display_w - 1, disp_x1))
                                disp_y1 = max(0, min(display_h - 1, disp_y1))
                                disp_x2 = max(0, min(display_w - 1, disp_x2))
                                disp_y2 = max(0, min(display_h - 1, disp_y2))
                                display_dets.append([disp_x1, disp_y1, disp_x2, disp_y2])
                        else:  # 'contain' and others (including roi_priority) behave like contain
                            scale = min(display_w / source_w, display_h / source_h)
                            final_w, final_h = int(source_w * scale), int(source_h * scale)
                            pad_x = max(0, (display_w - final_w) // 2)
                            pad_y = max(0, (display_h - final_h) // 2)
                            for x1, y1, x2, y2 in raw_dets:
                                disp_x1 = int(x1 * scale) + pad_x
                                disp_y1 = int(y1 * scale) + pad_y
                                disp_x2 = int(x2 * scale) + pad_x
                                disp_y2 = int(y2 * scale) + pad_y
                                expand = float((self.rt_cfg or {}).get('box_expand_ratio', 0.15))
                                bw = max(1, disp_x2 - disp_x1)
                                bh = max(1, disp_y2 - disp_y1)
                                dx = int(bw * expand)
                                dy = int(bh * expand)
                                disp_x1 -= dx; disp_y1 -= dy; disp_x2 += dx; disp_y2 += dy
                                disp_x1 = max(0, min(display_w - 1, disp_x1))
                                disp_y1 = max(0, min(display_h - 1, disp_y1))
                                disp_x2 = max(0, min(display_w - 1, disp_x2))
                                disp_y2 = max(0, min(display_h - 1, disp_y2))
                                display_dets.append([disp_x1, disp_y1, disp_x2, disp_y2])
                    tracks = self.trackers[i].update(display_dets)

                for track in tracks:
                    # Skip stale tracks that were not updated this frame
                    if getattr(track, 'time_since_update', 0) > 0:
                        continue
                    if track.just_started and track.hits < self.rt_cfg['tracker_min_hits']:
                        continue

                    # If track is locked, just draw it and skip recognition.
                    if track.is_locked:
                        draw_track(frame_to_show, track)
                        x1, y1, x2, y2 = track.bbox
                        track.last_center = ((x1 + x2) // 2, (y1 + y2) // 2)
                        continue

                    # If stable with a label, keep it without reclassifying
                    if track.label and track.still_frames >= self._label_stick_frames:
                        draw_track(frame_to_show, track)
                        continue

                    is_new_track = track.just_started and track.hits >= self.rt_cfg['tracker_min_hits']
                    if not is_new_track and self._tick_no % self.rt_cfg['embed_every_n_frames'] != 0:
                        # Draw known labels; otherwise, draw a neutral box so the user sees detections
                        if track.label:
                            draw_track(frame_to_show, track)
                        else:
                            x1, y1, x2, y2 = [int(c) for c in track.bbox]
                            cv2.rectangle(frame_to_show, (x1, y1), (x2, y2), (255, 255, 0), 2)
                        continue

                    # Use raw-frame crop to avoid quality loss and keep context near edges
                    crop = self._raw_crop_with_padding_from_display_bbox(i, track.bbox)
                    if crop.size == 0: continue

                    # For new tracks, show a neutral box while we classify
                    x1, y1, x2, y2 = [int(c) for c in track.bbox]
                    cv2.rectangle(frame_to_show, (x1, y1), (x2, y2), (255, 255, 0), 2)

                    k = self.retrieval_cfg['top_k']
                    vec = get_embedding(crop)
                    top_classes = search_faiss(vec, k, model_type="combo")

                    if not top_classes:
                        reject_or_mark_unknown(track)
                        continue

                    top1 = top_classes[0]
                    # Use strict acceptance on CPU: require combo_threshold and margin
                    combo_t = float(self.retrieval_cfg.get('combo_threshold', 0.88))
                    need_margin = float(self.retrieval_cfg.get('margin_threshold', 0.05))
                    margin = top1['score'] - (top_classes[1]['score'] if len(top_classes) > 1 else 0.0)

                    if top1['score'] >= combo_t and margin >= need_margin:
                        accept(track, top1['label'], top1['score'], "combo")
                        track.is_locked = True
                    elif top1['score'] >= combo_t:
                        # High score but weak margin: mark uncertain
                        uncertain(track)
                    else:
                        # Below threshold -> unknown
                        reject_or_mark_unknown(track)
                    
                    draw_track(frame_to_show, track)

            # ROI interactive overlay (draw clicked corners + lines)
            if self.is_interactive_roi_mode and self.drawing_roi_for_cam_idx == i:
                pts = getattr(self, 'roi_click_points', []) or []
                for (px, py) in pts:
                    cv2.circle(frame_to_show, (int(px), int(py)), 4, (255, 0, 0), -1)
                if len(pts) >= 2:
                    for a in range(len(pts) - 1):
                        cv2.line(frame_to_show, (int(pts[a][0]), int(pts[a][1])), (int(pts[a+1][0]), int(pts[a+1][1])), (255, 0, 0), 2)
                if len(pts) == 4:
                    cv2.line(frame_to_show, (int(pts[-1][0]), int(pts[-1][1])), (int(pts[0][0]), int(pts[0][1])), (255, 0, 0), 2)

            # Draw transient overlay message if any (centered)
            try:
                msg = (self.overlay_message or "").strip()
            except Exception:
                msg = ""
            if msg:
                h, w = frame_to_show.shape[:2]
                pad = 10
                (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                # Center horizontally and vertically
                cx = w // 2; cy = h // 2
                x1 = max(10, cx - (tw // 2) - pad)
                y1 = max(10, cy - (th // 2) - pad)
                x2 = min(w - 10, cx + (tw // 2) + pad)
                y2 = min(h - 10, cy + (th // 2) + pad)
                # Background
                cv2.rectangle(frame_to_show, (x1, y1), (x2, y2), (0, 0, 0), -1)
                # Text in blue (BGR)
                cv2.putText(frame_to_show, msg, (cx - tw // 2, cy + th // 2 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

            frames_to_show.append(frame_to_show)

        if self._tick_no % self.guide["predict_stride"] == 0:
            if self.guide["active"]:
                tx, ty, tol = self._current_target()
            else:
                tx, ty, tol = self.frame_width // 2, self.frame_height // 2, 100 

            for i in range(len(self.caps)):
                frame_for_detect = self._last_live[i] 
                bbox = self._detect_for_overlay(frame_for_detect, (tx, ty), tol)
                st = self.cam_state[i]
                st["bbox"] = bbox
                if bbox is not None:
                    bx, by = (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2
                    if st["last_xy"] is None:
                        st["stable"] = 1
                    else:
                        dx = abs(bx - st["last_xy"][0])
                        dy = abs(by - st["last_xy"][1])
                        if dx <= 4 and dy <= 4:
                            st["stable"] += 1
                    st["last_xy"] = (bx, by)
                else:  
                    st["stable"] = 0

        if self.guide["active"]:
            now = time.time()
            mode = self.guide.get("mode")
            if mode == "program":
                prog = self.guide.get("program") or []
                i = self.guide.get("prog_i", 0)
                if not prog or i >= len(prog):
                    self.stop_guided()
                else:
                    step = prog[i]
                    target_key = step.get("target")
                    if target_key == "center":
                        tx, ty = self.frame_width//2, self.frame_height//2
                    elif isinstance(target_key, int):
                        tx, ty = self._corner_targets(self.frame_width, self.frame_height)[target_key]
                    tol = self.guide["tol"]
            elif mode == "corners" and self.guide.get("seq"):
                tidx, _rk = self.guide["seq"][self.guide["seq_i"]]
                tx, ty = self.guide["targets"][tidx]
                tol = self.guide["tol"]
            else:
                tx, ty = self.frame_width//2, self.frame_height//2
                tol = self.guide["center_tol"]

            primary_cam_idx = 1
            st = self.cam_state[primary_cam_idx]

            ready = (
                st["bbox"] is not None and
                abs(((st["bbox"][0] + st["bbox"][2]) // 2) - tx) <= tol and
                abs(((st["bbox"][1] + st["bbox"][3]) // 2) - ty) <= tol and
                st["stable"] >= self.guide["stable_req"]
            )

            if ready and (now - self.guide["last_capture_ts"]) >= (self.guide["auto_delay_ms"]/1000.0):
                crops_per_cam, boxes_per_cam, full_frames = self.capture_crops_all(max_per_cam=1)

                novelty_ok = False
                min_novelty = self.guide.get("min_novelty", 0.15)
                for cam_i, crops in enumerate(crops_per_cam):
                    if not crops:
                        continue
                    # crops contain (image, info) tuples; compare by image array
                    current_img = crops[0][0] if isinstance(crops[0], (tuple, list)) else crops[0]
                    d = self._hist_diff(current_img, self.last_accept[cam_i]["crop"])
                    if d >= min_novelty:
                        novelty_ok = True; break 
                if novelty_ok:
                    self.guide["last_capture_ts"] = now
                    self.guide["flash_until"] = now + 0.30
                   
                    for cam_i, crops in enumerate(crops_per_cam):
                        if not crops:
                            continue
                        # Store only the image in last_accept for future comparisons
                        img0 = crops[0][0] if isinstance(crops[0], (tuple, list)) else crops[0]
                        self.last_accept[cam_i]["crop"] = img0
                        self.last_accept[cam_i]["bbox"] = boxes_per_cam[cam_i][0] if boxes_per_cam[cam_i] else None

                    if callable(self.on_guided_step):
                        try:
                            step_idx = self.guide["prog_i"] if mode == "program" else self.guide.get("seq_i", 0)
                            self.on_guided_step(step_idx, crops_per_cam, full_frames)
                        except Exception as e:
                            print("[guided] on_guided_step error:", e)

                    for s in self.cam_state:
                        s["stable"] = 0; s["last_xy"] = None

                    if mode == "program":
                        self.guide["prog_i"] += 1
                        if self.guide["prog_i"] >= len(self.guide["program"]):
                            self.stop_guided()
                    elif mode == "corners":
                        self.guide["seq_i"] += 1
                        if self.guide["seq_i"] >= len(self.guide["seq"]):
                            self.stop_guided()

        return frames_to_show
    
    def _raw_crop_with_padding_from_display_bbox(self, cam_index, disp_bbox):
        """Map a display-space bbox back to the raw camera frame and return a padded crop.
        Works for both 'contain' and 'cover' fit modes and respects ROI cropping.
        """
        raw = self._last_live_raw[cam_index]
        if raw is None or disp_bbox is None:
            return np.zeros((1,1,3), dtype=np.uint8)

        # Apply ROI offset if any
        roi = self.rois.get(cam_index)
        src = raw
        rx_off = ry_off = 0
        if roi:
            x, y, w, h = roi
            src = raw[y:y+h, x:x+w]
            rx_off, ry_off = x, y

        sh, sw = src.shape[:2]
        dh, dw = self.frame_height, self.frame_width
        fit_mode = (self._CFG.get("viewer", {}) or {}).get("fit_mode", "cover")

        x1d, y1d, x2d, y2d = [int(c) for c in disp_bbox]

        def inv_contain(xd, yd):
            s = min(dw / max(1, sw), dh / max(1, sh))
            final_w, final_h = int(sw * s), int(sh * s)
            pad_x = max(0, (dw - final_w) // 2)
            pad_y = max(0, (dh - final_h) // 2)
            xr = int((xd - pad_x) / max(1e-6, s))
            yr = int((yd - pad_y) / max(1e-6, s))
            return xr, yr

        def inv_cover(xd, yd):
            s = max(dw / max(1, sw), dh / max(1, sh))
            final_w, final_h = int(sw * s), int(sh * s)
            crop_x = max(0, (final_w - dw) // 2)
            crop_y = max(0, (final_h - dh) // 2)
            xr = int((xd + crop_x) / max(1e-6, s))
            yr = int((yd + crop_y) / max(1e-6, s))
            return xr, yr

        inv = inv_cover if fit_mode == "cover" else inv_contain
        rx1, ry1 = inv(x1d, y1d)
        rx2, ry2 = inv(x2d, y2d)
        rx1, rx2 = min(rx1, rx2), max(rx1, rx2)
        ry1, ry2 = min(ry1, ry2), max(ry1, ry2)

        # add ROI offsets
        rx1 += rx_off; rx2 += rx_off
        ry1 += ry_off; ry2 += ry_off

        h_raw, w_raw = raw.shape[:2]
        rx1 = max(0, min(w_raw - 1, rx1)); rx2 = max(0, min(w_raw - 1, rx2))
        ry1 = max(0, min(h_raw - 1, ry1)); ry2 = max(0, min(h_raw - 1, ry2))
        if rx2 <= rx1 or ry2 <= ry1:
            return np.zeros((1,1,3), dtype=np.uint8)

        box_w, box_h = rx2 - rx1, ry2 - ry1
        pad_w, pad_h = int(box_w * float(self.pad_pct)), int(box_h * float(self.pad_pct))
        px1 = max(0, rx1 - pad_w)
        py1 = max(0, ry1 - pad_h)
        px2 = min(w_raw, rx2 + pad_w)
        py2 = min(h_raw, ry2 + pad_h)
        if px2 <= px1 or py2 <= py1:
            return np.zeros((1,1,3), dtype=np.uint8)
        return raw[py1:py2, px1:px2].copy()
    def capture_all(self, run_recognition=False):
        frames, predictions = [], []
        for cap in self.caps:
            if cap is None or not cap.isOpened():
                frames.append(self.placeholder_image.copy())
                predictions.append([])
                continue
            ret,frame = cap.read()
            if not ret:
                frames.append(self.placeholder_image.copy())
                predictions.append([])
                continue
            else:
                annotated_frame = cv2.resize(frame, (self.frame_width, self.frame_height), interpolation=cv2.INTER_AREA)
                labels = []
                if self.yolo_model:
                    results = self.yolo_model(
                        annotated_frame,
                        imgsz=self.det_imgsz,
                        conf=self.det_conf,
                        iou=self.det_iou,
                        device=self.det_device,
                        verbose=False,
                    )
                    if results and results[0].boxes:
                        for box in results[0].boxes:
                            x1, y1, x2, y2 = [int(c) for c in box.xyxy[0]]
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                            labels.append({"label": "object", "score": float(box.conf)})

                          
                predictions.append(labels or [])
                frames.append(annotated_frame)
        return frames, predictions
    

    def stop(self):
        self.running = False
        self._stop_ev.set()
        for cap in self.caps:
            if cap is not None and cap.isOpened():
                cap.release()
        self.caps = [None]*3

    def _fit_to_canvas(self, img, target_w, target_h, mode="auto", bar_tol=0.08):
        h, w = img.shape[:2]
        if w == 0 or h == 0:
            return np.zeros((target_h, target_w, 3), dtype=np.uint8)

        if mode == "stretch":
            return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)

        s_contain = min(target_w / w, target_h / h)
        s_cover   = max(target_w / w, target_h / h)

        def do_contain():
            new_w, new_h = int(w * s_contain), int(h * s_contain)
            resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            x = (target_w - new_w) // 2
            y = (target_h - new_h) // 2
            canvas[y:y+new_h, x:x+new_w] = resized
            # bar ratios (useful if you keep 'auto')
            return canvas, (target_w - new_w) / target_w, (target_h - new_h) / target_h

        def do_cover():
            new_w, new_h = int(w * s_cover), int(h * s_cover)
            resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            x = max(0, (new_w - target_w) // 2)
            y = max(0, (new_h - target_h) // 2)
            return resized[y:y+target_h, x:x+target_w], 0.0, 0.0

        if mode == "contain":
            return do_contain()[0]
        if mode == "cover":
            return do_cover()[0]

        # mode == "auto"
        canvas, bar_x, bar_y = do_contain()
        if bar_x > bar_tol or bar_y > bar_tol:
            return do_cover()[0]
        return canvas

    def set_rois(self, rois):
        """Allows updating the ROIs dictionary after initialization."""
        self.rois = rois
        print(f"[INFO] ROIs have been updated: {rois}")

    def _yolo_crops_from_frame(self, frame_bgr):
        """ Run yolo on a single frame, return list of (crop_bgr, (x1,y1,x2,y2)), If no detections, return []"""
        if self.yolo_model is None:
            return []
        results = self.yolo_model(
            frame_bgr,
            imgsz=self.det_imgsz,
            conf=self.det_conf,
            iou=self.det_iou,
            device=self.det_device,
            verbose=False,
        )
        crops = []
        for res in results:
           
            if res.boxes is None or len(res.boxes) == 0:
                continue
            xyxy = res.boxes.xyxy.cpu().numpy().astype(int)  # shape (N,4)
            h, w = frame_bgr.shape[:2]

            for x1, y1, x2, y2 in xyxy:
                # clamp
                x1 = max(0, x1); y1 = max(0, y1)
                x2 = min(w, x2); y2 = min(h, y2)
                if x2 > x1 and y2 > y1:
                    crop = frame_bgr[y1:y2, x1:x2].copy()
                    crops.append((crop, (x1, y1, x2, y2)))
        return crops

    def capture_crops_all(self, max_per_cam=1):
        """
        Capture object crops for all cameras.

        Returns a triple:
          - crops_per_cam: list of per-camera lists. Each item is a tuple
            (crop_bgr, info_dict) where info_dict contains at least:
              {"relative_bbox": (x1, y1, x2, y2)} in crop coordinates.
          - boxes_per_cam: retained for compatibility; list of per-camera lists
            with the crop box (x1,y1,x2,y2) in raw-frame coordinates.
          - full_frames: list of the last raw frames (BGR) used per camera.
        """
        crops_per_cam, boxes_per_cam, full_frames = [], [], []
        for i, cap in enumerate(self.caps):
            raw = self._last_live_raw[i]
            if raw is None or not self.guide.get("active"):
                crops_per_cam.append([])
                boxes_per_cam.append([])
                full_frames.append(None)
                continue

            full_frames.append(raw)

            # Use the raw, oriented frame for detection.
            source_frame_for_detection = raw
            cam_roi = self.rois.get(i)
            if cam_roi:
                try:
                    x, y, w, h = cam_roi
                    # If ROI is defined, perform detection only within that region
                    source_frame_for_detection = raw[y:y+h, x:x+w]
                except Exception as e:
                    print(f"[WARN] Failed to apply ROI for capture on cam {i}: {e}")

            yolo_crops = self._yolo_crops_from_frame(source_frame_for_detection)
            if not yolo_crops:
                crops_per_cam.append([])
                boxes_per_cam.append([])
                continue

            # If multiple objects are found, pick the largest one (by area)
            _best_crop, best_bbox_relative = max(
                yolo_crops, key=lambda item: item[0].shape[0] * item[0].shape[1]
            )

            # --- Calculate padded crop from the original raw frame ---
            source_h, source_w = raw.shape[:2]
            padding_percent = float(self.pad_pct)

            # Adjust bbox to be relative to the full raw frame if ROI was used
            roi_x_offset = cam_roi[0] if cam_roi else 0
            roi_y_offset = cam_roi[1] if cam_roi else 0
            raw_x1 = int(best_bbox_relative[0] + roi_x_offset)
            raw_y1 = int(best_bbox_relative[1] + roi_y_offset)
            raw_x2 = int(best_bbox_relative[2] + roi_x_offset)
            raw_y2 = int(best_bbox_relative[3] + roi_y_offset)

            box_w = max(0, raw_x2 - raw_x1)
            box_h = max(0, raw_y2 - raw_y1)
            pad_w = int(box_w * padding_percent)
            pad_h = int(box_h * padding_percent)

            padded_x1 = max(0, raw_x1 - pad_w)
            padded_y1 = max(0, raw_y1 - pad_h)
            padded_x2 = min(source_w, raw_x2 + pad_w)
            padded_y2 = min(source_h, raw_y2 + pad_h)

            if padded_x2 <= padded_x1 or padded_y2 <= padded_y1:
                crops_per_cam.append([])
                boxes_per_cam.append([])
                continue

            # Crop from the original full raw frame (BGR)
            crop_bgr = raw[padded_y1:padded_y2, padded_x1:padded_x2].copy()

            # Compute object bbox relative to the crop box
            rel_x1 = max(0, raw_x1 - padded_x1)
            rel_y1 = max(0, raw_y1 - padded_y1)
            rel_x2 = max(0, min(crop_bgr.shape[1], raw_x2 - padded_x1))
            rel_y2 = max(0, min(crop_bgr.shape[0], raw_y2 - padded_y1))
            info = {"relative_bbox": (int(rel_x1), int(rel_y1), int(rel_x2), int(rel_y2))}

            crops_per_cam.append([(crop_bgr, info)] * max_per_cam)
            boxes_per_cam.append([(padded_x1, padded_y1, padded_x2, padded_y2)] * max_per_cam)

        return crops_per_cam, boxes_per_cam, full_frames


