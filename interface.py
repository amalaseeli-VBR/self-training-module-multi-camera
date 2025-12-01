import cv2
import numpy as np
import tkinter as tk
from tk_inter_functions_1 import ThreeCameraViewer
from fetch_product import fetch_product_name_with_barcode
from tkinter import ttk
from tkinter import messagebox
from PIL import Image, ImageTk
import sys, os
# Avoid importing ultralytics/torch at module import time; import lazily later
import re 
import subprocess
import threading
import yaml
from crop_and_embed import (
    generate_and_save_augmentations,
    save_embeddings_for_saved_images,
    set_config as set_embed_config,
    invalidate_faiss_index,
    warmup_embedding_models,
)
from save_embedding_to_local_db import fetch_all_records_with_images, db
from config_utils import (
    load_global_cfg,
    LOGO_PATH as logo_path,
    MODEL_PATH as model_path,
    ROI_PATH,
    load_roi_from_config,
    save_rois_to_config,
    get_data_dir,
    log_debug,
)


_GLOBAL_CFG = load_global_cfg()
set_embed_config(_GLOBAL_CFG)
try:
    # Log startup and resolved data dir early so users can find the folder
    log_debug(f"Startup: data_dir={get_data_dir()}")
except Exception:
    pass

# Prefer GPU automatically if available and not explicitly set in config
try:
    import torch  # type: ignore
    det = _GLOBAL_CFG.get("detector", {}) or {}
    if not isinstance(det, dict):
        det = {}
        _GLOBAL_CFG["detector"] = det
    dev_cfg = det.get("device")
    if not isinstance(dev_cfg, str) or not dev_cfg.strip():
        det["device"] = "cuda" if hasattr(torch, "cuda") and torch.cuda.is_available() else "cpu"
except Exception:
    # Leave whatever the config resolved to
    pass

yolo = None

class ScrollableFrame(tk.Frame):
    """A vertical scrollable frame; put your widgets in `self.content`."""
    def __init__(self, parent, *args, **kwargs):
        super().__init__(parent, *args, **kwargs)

        self.canvas = tk.Canvas(self, highlightthickness=0)
        self.vbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vbar.set)

        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.vbar.grid(row=0, column=1, sticky="ns")

        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self.content = tk.Frame(self.canvas)
        self.content_id = self.canvas.create_window((0, 0), window=self.content, anchor="nw")

        self.content.bind("<Configure>", self._on_content_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
     
        self.canvas.configure(yscrollincrement=24)
        self.canvas.bind("<Enter>", self._activate_mousewheel)
        self.canvas.bind("<Leave>", self._deactivate_mousewheel)
        

    def _on_content_configure(self, _evt=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, evt):
        self.canvas.itemconfigure(self.content_id, width=evt.width)

    def _activate_mousewheel(self, _evt=None):
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)
    
    def _deactivate_mousewheel(self, _evt=None):
        self.canvas.unbind("<MouseWheel>")

    def _on_mousewheel(self, event):
      
        step = -1 if event.delta > 0 else 1
        if abs(event.delta) >= 120:
            lines = int(abs(event.delta) / 120) * 3 
        else:
            lines = 3  
        self.canvas.yview_scroll(step * lines, "units")

def center_window(window, width, height):
    screen_width = window.winfo_screenwidth()
    screen_height = window.winfo_screenheight()
    x = (screen_width // 2) - (width // 2)
    y = (screen_height // 2) - (height // 2)
    window.geometry(f"{width}x{height}+{x}+{y}")


entry = None
result_entry = None
name_var = None 

def _update_product_name_entry(product_name, button_widget):
    """Helper to update the GUI from the main thread."""
    name_var.set(product_name or "")
    if product_name:
        result_entry.config(state="normal")
        result_entry.delete(0, tk.END)
        result_entry.insert(0, product_name)
        result_entry.config(state="readonly", readonlybackground="green", fg="white")
    else:
        result_entry.config(state="normal")
        result_entry.delete(0, tk.END)
        result_entry.insert(0, "No product found.")
        result_entry.config(state="readonly", readonlybackground="red", fg="white")
    # Re-enable the specific button that was clicked
    button_widget.config(state="normal")

def lookup_product(button_widget):
    """Wrapper to run barcode lookup in a separate thread."""
    barcode = entry.get().strip()
    if not barcode:
        messagebox.showwarning("Input Error", "Please enter a barcode.")
        return
    
    # Disable the button to prevent multiple clicks
    button_widget.config(state="disabled")

    def _task():
        product_name = fetch_product_name_with_barcode(barcode)
        # Pass the button to the UI update function so it can be re-enabled
        root.after(0, lambda: _update_product_name_entry(product_name, button_widget))

    threading.Thread(target=_task, daemon=True).start()


def normalize(s:str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^0-9a-zA-Z]+", " ", s or "")).strip().lower()

def matches(predicted_label:str, target_label:str) -> bool:
    """Check if predicted label matches target label"""
    pred = normalize(predicted_label)
    target = normalize(target_label)
    if not pred or not target:
        return False
    return pred == target

def evaluate_batch(locked_entry, predicted_per_camera_labels):
    
    correct = wrong = missed = 0
    wrong_examples = []
   

    for cam_id, predicted_labels in enumerate(predicted_per_camera_labels):
        labels = []
        if predicted_labels and isinstance(predicted_labels[0], dict):
            labels = [predict_label.get("label", "") for predict_label in predicted_labels]
        else:
            labels = predicted_labels or []
        if not labels:
            missed += 1
            continue
        elif any(matches(pred_label, locked_entry) for pred_label in labels):
            correct += 1
        else:
            wrong += 1
            wrong_examples.append((cam_id, labels[:3]))
    return {"correct": correct, "wrong": wrong, "missed": missed, "wrong_examples": wrong_examples}


class TrafficLight(tk.Canvas):
    def __init__(self, parent, diameter = 26, gap = 10, **kwargs):
        w = 3 *diameter + 2*gap
        super().__init__(parent, width = w, height = diameter, highlightthickness = 0, bg = kwargs.pop("bg", parent.cget("bg")))
        self.d = diameter
        self.gap = gap
        self.ids = {
            "red": self.create_oval(0,0, diameter, diameter, fill = "#3b0f0f", outline = ""),
            "yellow": self.create_oval(diameter+gap, 0, 2*diameter+gap, diameter, fill="#3b3b0f", outline=""),
            "green":  self.create_oval(2*diameter+2*gap, 0, 3*diameter+2*gap, diameter, fill="#0f3b17", outline=""),
        }
        self.colors_on  = {"red":"#ff4d4d","yellow":"#ffd24d","green":"#54e07a"}
        self.colors_dim = {"red":"#3b0f0f","yellow":"#3b3b0f","green":"#0f3b17"}
        self.current_state = "off"
        self._blink_job = None
        self._blink_on = True
        self.set("off")
       
    def _render(self, on= True):
        for key, oid in self.ids.items():
            if self.current_state == key and on :
                fill = self.colors_on[key]
            else:
                fill = self.colors_dim[key]
            self.itemconfig(oid, fill = fill)


    def set(self, state: str):
        self.current_state = state
        self.stop_blink()
        if state == "off":
            # all dim
            for k, oid in self.ids.items():
                self.itemconfig(oid, fill=self.colors_dim[k])
        else:
            self._render(on=True)

    def start_blink(self, state: str, period_ms=450):
        self.current_state = state
        self.stop_blink()
        self._blink_on = True

        def _tick():
            self._render(on=self._blink_on)
            self._blink_on = not self._blink_on
            self._blink_job = self.after(period_ms, _tick)

        _tick()

    

    def stop_blink(self):
        if self._blink_job is not None:
            try:
                self.after_cancel(self._blink_job)
            except Exception:
                pass
        self._blink_job = None
        # show steady state if not off
        if self.current_state != "off":
            self._render(on=True)


def scan_training_data_folder(filter_label: str | None = None):
    """Scans known 'training_data' locations and returns image records.
    If `filter_label` is provided, only that product's folder is scanned.
    Looks in AppData (primary), the EXE folder, and current working dir.
    """
    base_candidates = []
    try:
        base_candidates.append(get_data_dir())  # AppData for frozen builds
        # When frozen, also check alongside the executable in case user copied a folder there
        if getattr(sys, "frozen", False):
            base_candidates.append(os.path.dirname(sys.executable))
        # As a last resort, check the CWD and the script directory
        base_candidates.append(os.getcwd())
        base_candidates.append(os.path.dirname(os.path.abspath(__file__)))
    except Exception:
        pass

    seen_paths = set()
    all_images = []
    image_id_counter = 1

    # Mirror the label -> folder transform used by the image saver
    safe_label = None
    if filter_label:
        safe_label = "".join(c for c in filter_label if c.isalnum() or c in (' ', '_')).rstrip().replace(' ', '_')

    for base in base_candidates:
        training_data_path = os.path.join(base, 'training_data')
        if not os.path.isdir(training_data_path):
            continue

        if safe_label:
            candidates = [safe_label] if os.path.isdir(os.path.join(training_data_path, safe_label)) else []
        else:
            candidates = sorted([d for d in os.listdir(training_data_path) if os.path.isdir(os.path.join(training_data_path, d))])

        for product_name in candidates:
            product_path = os.path.join(training_data_path, product_name)
            if not os.path.isdir(product_path):
                continue
            for root, _, files in os.walk(product_path):
                for file in sorted(files):
                    if file.lower().endswith((".jpg", ".jpeg", ".png")):
                        image_path = os.path.join(root, file)
                        if image_path in seen_paths:
                            continue
                        seen_paths.add(image_path)
                        all_images.append({"id": image_id_counter, "label": product_name, "image_path": image_path})
                        image_id_counter += 1

    return all_images

def open_database_viewer(product_label: str | None = None):
    """Creates and shows a Toplevel window to browse saved images.
    If product_label is provided, only images for that product are listed.
    """
    # Resolve filter from current selection if not explicitly provided
    if product_label is None and 'name_var' in globals() and name_var is not None:
        product_label = name_var.get().strip() or None

    # Enforce that a product must be looked up first
    if not product_label:
        messagebox.showwarning("Missing product name", "Please look up the product first.")
        return

    viewer_win = tk.Toplevel(root)
    title_suffix = f" - {product_label}" if product_label else ""
    viewer_win.title(f"Database Image Viewer{title_suffix}")
    center_window(viewer_win, 900, 600)
    viewer_win.configure(bg="#074161")

    # --- Left side: List of images ---
    list_frame = tk.Frame(viewer_win, bg="#03202F")
    list_frame.pack(side="left", fill="y", padx=5, pady=5)

    header_text = "Saved Images"
    if product_label:
        header_text += f" for: {product_label}"
    tk.Label(list_frame, text=header_text, font=("Arial", 12, "bold"), fg="white", bg="#03202F").pack(pady=5)

    tree = ttk.Treeview(list_frame, columns=("ID", "Label"), show="headings", selectmode="browse")
    tree.heading("ID", text="ID")
    tree.heading("Label", text="Product Label")
    tree.column("ID", width=60, anchor="center")
    tree.column("Label", width=200)
    tree.pack(fill="both", expand=True)

    image_frame = tk.Frame(viewer_win, bg="#000000")
    image_frame.pack(side="right", fill="both", expand=True, padx=5, pady=5)
    img_display_label = tk.Label(image_frame, bg="black")
    img_display_label.pack(fill="both", expand=True)

    log_debug(f"Viewer open for label='{product_label}'")
    records = scan_training_data_folder(product_label)
    if not records:
        if product_label:
            messagebox.showinfo("No Images Found", f"No images found for product: {product_label}", parent=viewer_win)
        else:
            messagebox.showinfo("No Images Found", "The 'training_data' folder is empty or does not exist.", parent=viewer_win)
        viewer_win.destroy()
        log_debug("Viewer: no records found")
        return

    for record in records:
        tree.insert("", "end", values=(record["id"], record["label"]))

    def on_tree_select(event):
        selected_item = tree.selection()
        if not selected_item:
            return

        item_values = tree.item(selected_item[0])['values']
        record_id = item_values[0]

        # Find the full record for the selected ID
        selected_record = next((r for r in records if r["id"] == record_id), None)
        if not selected_record or not selected_record.get("image_path"):
            return

        try:
            img_path = selected_record["image_path"]
            if not os.path.exists(img_path):
                img_display_label.config(image='', text=f"Image not found:\n{img_path}", fg="red", font=("Arial", 12))
                return

            img = Image.open(img_path)
            img.thumbnail((image_frame.winfo_width(), image_frame.winfo_height() - 10))
            tk_img = ImageTk.PhotoImage(img)
            img_display_label.config(image=tk_img, text="")
            img_display_label.image = tk_img # Keep a reference
        except Exception as e:
            img_display_label.config(image='', text=f"Error loading image:\n{e}", fg="red")

    tree.bind("<<TreeviewSelect>>", on_tree_select)

def open_data_folder():
    """Open the training_data folder so the user can see where images are written."""
    try:
        candidates = [get_data_dir()]
        if getattr(sys, "frozen", False):
            candidates.append(os.path.dirname(sys.executable))
        candidates.append(os.getcwd())
        for base in candidates:
            p = os.path.join(base, 'training_data')
            if os.path.isdir(p):
                os.startfile(p)
                return
        # Create the primary location if needed
        primary = os.path.join(get_data_dir(), 'training_data')
        os.makedirs(primary, exist_ok=True)
        os.startfile(primary)
    except Exception as e:
        messagebox.showerror("Open Folder", f"Could not open data folder: {e}")

def run_inference_app():
    """Launches the 3codr.exe application from the 3CODR folder."""
    try:
        base_dir = get_data_dir()
        # Expect the executable at <project_root>/3CODR/3codr.exe
        exe_path = os.path.join(base_dir, '3CODH', '3CODH.exe')

        if not os.path.exists(exe_path):
            messagebox.showerror(
                "File Not Found",
                f"The application '3codH.exe' was not found at the expected path:\n{os.path.abspath(exe_path)}",
            )
            return
        # Run with working directory set to the 3CODR folder
        subprocess.Popen([exe_path], cwd=os.path.dirname(exe_path))
    except Exception as e:
        messagebox.showerror("Execution Error", f"Failed to start 3codr.exe:\n{e}")

def interface():
    global entry, result_entry, name_var, root

    per_cam_store = [[], [], []]
    root = tk.Tk()
    root.title("Self-Training Module")
    root.geometry("1220x600")
    root.configure(bg="#f0f0f0")
    center_window(root, 1220, 900)

    root.resizable(False, False)

    root.grid_rowconfigure(0, weight=0) 
    root.grid_rowconfigure(1, weight=1)  
    root.grid_columnconfigure(0, weight=1)

    # top bar (3 live views)
    video_frame = tk.Frame(root, bg="#074161")
    video_frame.grid(row=0, column=0, pady=3, sticky="nsew")
    video_frame.grid_rowconfigure(0, weight=1)

    camera_names = [
        "Left Camera",
        "Top Camera",
        "Right Camera"
    ]
    
    video_labels = []
    for i in range(3):
        video_frame.grid_columnconfigure(i, weight=1)
        cam_frame = tk.Frame(video_frame, bg="#074161", bd=0, highlightthickness=0)
        cam_frame.grid(row=0, column=i, sticky="nsew", padx=1)
        cam_frame.grid_rowconfigure(1, weight=1)

        title_label = tk.Label(cam_frame, text=f"CAM {i+1} - {camera_names[i]}", font=("Arial", 10, "bold"), fg="white", bg="#074161")
        title_label.grid(row=0, column=0, sticky="ew")

        video_label = tk.Label(cam_frame, bg='#000000', bd=0, highlightthickness=0)
        video_label.grid(row=1, column=0, sticky="nsew")
        video_labels.append(video_label)

    my_rois = load_roi_from_config() or {}

    def on_roi_defined(cam_index, new_roi):
        """Callback function for when the user draws an ROI for a specific camera."""
        if new_roi and new_roi[2] > 10 and new_roi[3] > 10: # Check for valid size
            print(f"New ROI for Cam {cam_index} defined by user: {new_roi}")
            my_rois[cam_index] = new_roi
            camera_viewer.set_rois(my_rois)
            save_rois_to_config(my_rois)
            messagebox.showinfo("ROI Set", f"ROI for {camera_names[cam_index]} has been set and saved.")
            # Trigger the next prompt if needed
            root.after(200, prompt_for_next_roi)
        else:
            messagebox.showwarning("ROI Error", "The selected ROI is too small. Please try again.")
            # Re-enable drawing for the same camera
            root.after(200, lambda: prompt_for_roi(cam_index))

    camera_viewer = ThreeCameraViewer(root, video_labels, cam_ids = (2,1,0), frame_size=(400,450), yolo=yolo, rois=my_rois, config=_GLOBAL_CFG)
    camera_viewer.start(interval_ms=50)

    # Load detector + warm up embedding models in the background so UI appears instantly
    def _startup_warmup():
        try:
            camera_viewer.set_overlay_message("Loading detector...")
        except Exception:
            pass
        det = None
        try:
            if not os.path.exists(model_path):
                raise FileNotFoundError(model_path)
            # Import YOLO lazily to avoid crashing startup if torch is unavailable
            try:
                from ultralytics import YOLO as _YOLO
            except Exception as e:
                raise RuntimeError(f"Failed to import ultralytics/torch: {e}")
            det = _YOLO(model_path)
            try:
                det.fuse()
            except Exception:
                pass
            # Set on viewer as soon as ready
            def _attach():
                try:
                    # Attach the loaded detector to the viewer
                    camera_viewer.set_yolo_model(det)
                    # Also set the legacy global variable so any old checks work
                    global yolo
                    yolo = det
                except Exception:
                    pass
            root.after(0, _attach)
            # Best-effort warmup pass (small and quick)
            try:
                import numpy as _np
                imgsz = int((_GLOBAL_CFG.get("detector", {}) or {}).get("imgsz", 384))
                device = (_GLOBAL_CFG.get("detector", {}) or {}).get("device", "cpu")
                dummy = _np.zeros((imgsz, imgsz, 3), dtype=_np.uint8)
                det(dummy, imgsz=imgsz, conf=0.01, iou=0.5, device=device, verbose=False)
            except Exception:
                pass
        except Exception as e:
            messagebox.showerror("Detector Load Error", f"Failed to load YOLO model:\n{e}")
        finally:
            try:
                camera_viewer.set_overlay_message("Preparing training models...")
            except Exception:
                pass
            try:
                warmup_embedding_models()
            finally:
                try:
                    camera_viewer.set_overlay_message("")
                except Exception:
                    pass
    threading.Thread(target=_startup_warmup, daemon=True).start()

    NUM_POSITIONS = 10

    scroll = ScrollableFrame(root, bg="#074161")
    scroll.grid(row=1, column=0, sticky="nsew", padx=3, pady=3)

    scroll.content.grid_rowconfigure(0, weight=0) 
    scroll.content.grid_rowconfigure(1, weight=1)  
    scroll.content.grid_columnconfigure(0, weight=1)

    def prompt_for_roi(cam_index):
        messagebox.showinfo("Setup Required", f"ROI for '{camera_names[cam_index]}' is not set.\n\nPlease draw a rectangle on its view to define the focus area.")
        camera_viewer.enable_roi_drawing(cam_index, on_roi_defined)

    _roi_prompt_started = {"done": False}
    def prompt_for_next_roi():
        """Finds the next camera without an ROI and prompts the user."""
        for i in range(len(camera_names)):
            if i not in my_rois:
                prompt_for_roi(i)
                return
        _roi_prompt_started["done"] = True

    def _wait_for_cameras_then_prompt():
        if _roi_prompt_started["done"]:
            return
        try:
            ready = camera_viewer.ready_for_roi()
        except Exception:
            ready = False
        if ready:
            prompt_for_next_roi()
        else:
            root.after(500, _wait_for_cameras_then_prompt)

    # Preview container (hidden by default)
    croped_preview = tk.Frame(scroll.content, bg = "#0B2433")
    PREVIEW_GRID = dict(row=0, column=0, sticky="ew", padx=3, pady=3)
    root.after(500, _wait_for_cameras_then_prompt)
    def _show_preview():
        croped_preview.grid(**PREVIEW_GRID)

    def _hide_preview():
        croped_preview.grid_remove()

    thumbnail_frame = tk.Frame(croped_preview, bg = "#0B2433")
    thumbnail_frame.grid(row=0, column=0, sticky="ew")
    
    croped_preview.grid_rowconfigure(0, weight=1)
    croped_preview.grid_columnconfigure(0, weight=1)
    for c in range(3):
        thumbnail_frame.grid_columnconfigure(c, weight=1)

    def _on_train_click():
        """Handles the train button click by offloading the work to a background thread."""
        label_text = name_var.get().strip() # e.g. "My Product"
        if not label_text:
            messagebox.showwarning("Missing product name", "Please look up / enter the product name first.")
            return
        if not training_crops:
            messagebox.showinfo("No Images", "Please capture images first.")
            return
        
        # The training_crops is a list of groups, where each group is a list of (img_data, path) tuples.
        # The save_embeddings_for_saved_images function expects a flat list of file paths.
        all_image_paths = [file_path for group in training_crops for _, file_path in group]
        
        # Disable button to prevent multiple clicks
        train_btn.config(state="disabled", text="Training...")

        # Pause live detection while training to avoid contention and NMS slowdowns
        prev_yolo_model = camera_viewer.yolo_model
        try:
            camera_viewer.set_yolo_model(None)
            camera_viewer.set_overlay_message("Training in progress - detection paused")
        except Exception:
            pass

        # Ensure clean overlay message text for training pause
        try:
            camera_viewer.set_overlay_message("Training in progress - detection paused")
        except Exception:
            pass


        def _training_task():
            """The actual work that runs in the background."""
            try:
                # This function will now raise an exception on failure
                save_embeddings_for_saved_images(label_text, all_image_paths, progress_cb=_progress_cb2)
                # Rebuild FAISS index immediately so recognition uses new embeddings right away
                try:
                    from crop_and_embed import rebuild_faiss_index_now
                    rebuild_faiss_index_now()
                except Exception:
                    # Fallback: mark for lazy rebuild on next recognition
                    invalidate_faiss_index()
                
                def _update_ui_on_success():
                    msg = f"Successfully saved embeddings for {len(all_image_paths)} augmented images."
                    messagebox.showinfo("Training Complete", msg)
                    try:
                        if training_dialog.get("win") and training_dialog["win"].winfo_exists():
                            training_dialog["win"].destroy()
                    except Exception:
                        pass
                    _clear_training_ui()
                    camera_viewer.stop_guided()
                    test_button.config(state="normal", bg="#654FF5")
                    train_btn.config(state="normal", text="Train")
                
                root.after(0, _update_ui_on_success)

            except Exception as e:
                print(f"[ERROR] The training task failed: {e}")
                
                def _update_ui_on_error(error_message):
                    messagebox.showerror("Training Failed", f"Could not save embeddings to the database.\n\nError: {error_message}\n\nPlease check the database connection and console logs for more details.")
                    try:
                        if training_dialog.get("win") and training_dialog["win"].winfo_exists():
                            training_dialog["win"].destroy()
                    except Exception:
                        pass
                    train_btn.config(state="normal", text="Train") # Re-enable train button on failure
                    test_button.config(state="normal", bg="#654FF5") # Also re-enable test button
                
                root.after(0, lambda err=e: _update_ui_on_error(err))
            finally:
                # Restore detection after training completes or fails
                def _restore_detection():
                    try:
                        camera_viewer.set_yolo_model(prev_yolo_model)
                        camera_viewer.set_overlay_message("")
                    except Exception:
                        pass
                root.after(0, _restore_detection)

        # Show progress dialog and set up callback before starting the worker
        training_dialog = {"win": None, "bar": None, "lbl": None, "total": len(all_image_paths)}

        def _show_progress_dialog():
            win = tk.Toplevel(root)
            win.title("Training")
            win.transient(root)
            try:
                win.grab_set()
            except Exception:
                pass
            center_window(win, 420, 140)
            tk.Label(win, text=f"Training: {label_text}", font=("Arial", 12, "bold")).pack(pady=(10, 2))
            lbl = tk.Label(win, text="Loading modelsâ¦", font=("Arial", 11))
            lbl.pack(pady=(0, 6))
            # Ensure ASCII-only text to avoid mojibake on some Windows setups
            lbl.config(text="Loading models...")
            bar = ttk.Progressbar(win, mode="determinate", length=360, maximum=max(1, len(all_image_paths)))
            bar.pack(pady=(0, 10))
            training_dialog["win"] = win
            training_dialog["bar"] = bar
            training_dialog["lbl"] = lbl

            def _on_close():
                # Prevent accidental close during training
                pass
            win.protocol("WM_DELETE_WINDOW", _on_close)

        root.after(0, _show_progress_dialog)

        def _progress_cb(done, total, stage=None):
            def _ui():
                win = training_dialog.get("win")
                bar = training_dialog.get("bar")
                lbl = training_dialog.get("lbl")
                if not win or not bar or not lbl or not win.winfo_exists():
                    return
                if stage == "embed":
                    lbl.config(text=f"Embedding {min(done, total)}/{max(1,total)}â¦")
                    try:
                        bar.config(maximum=max(1, total))
                    except Exception:
                        pass
                    bar["value"] = min(done, total)
                    # Normalize text and keep accurate counts
                    lbl.config(text=f"Embedding {min(done, total)}/{max(1, total)}...")
                    # Re-assert progress text with ASCII to avoid garbled glyphs
                    lbl.config(text=f"Embedding {min(done, total)}/{max(1, total)}...")
                elif stage == "save":
                    lbl.config(text="Saving to databaseâ¦")
                    bar["value"] = max(1, total)
                    lbl.config(text="Saving to database...")
                    # Normalize label text to ASCII-friendly form
                    lbl.config(text="Saving to database...")
            root.after(0, _ui)

        # Alternate progress callback with friendlier wording
        def _progress_cb2(done, total, stage=None):
            def _ui2():
                win = training_dialog.get("win")
                bar = training_dialog.get("bar")
                lbl = training_dialog.get("lbl")
                if not win or not bar or not lbl or not win.winfo_exists():
                    return
                if stage == "embed":
                    lbl.config(text=f"Saving images {min(done, total)}/{max(1,total)}")
                    try:
                        bar.config(maximum=max(1, total))
                    except Exception:
                        pass
                    bar["value"] = min(done, total)
                elif stage == "save":
                    lbl.config(text="Saving to database")
                    bar["value"] = max(1, total)
            root.after(0, _ui2)


        threading.Thread(target=_training_task, daemon=True).start()

    # Initially hidden until we have crops
    train_btn = tk.Button(
        croped_preview, text="Train", font=("Arial", 12, "bold"),
        bg="#057224", fg="white", activebackground="#04621E",
        padx=12, pady=8, command=_on_train_click
    )
    train_btn.grid(row=1, column=0, sticky="e", padx=6, pady=(0, 8))
    train_btn.grid_remove()

    thumb_img_refs = []
    training_crops = []
    locked_label = {"value": None}

    def on_test_start():
       
        if not name_var.get().strip():
            messagebox.showwarning("Missing product name", "Please look up a product first.")
            return
        if not any(cap and cap.isOpened() for cap in camera_viewer.caps):
            messagebox.showerror("No camera", "No cameras are open.")
            return
        if camera_viewer.guide.get("active"):
            messagebox.showwarning("Action Blocked", "Please stop the current 'Capture images' session before starting a test.")
            return

        locked_entry = name_var.get().strip()
        open_cam_count = sum(1 for cap in camera_viewer.caps if cap and cap.isOpened())
        show_test_panel(locked_entry, NUM_POSITIONS, open_cam_count)

    def show_test_panel(gt, num_positions, open_cam_count):
        # Hide the instructions block and mount a test panel in its place.
        try:
            border_frame.grid_remove()
        except Exception:
            pass

        SCHEME = {
            "fail": {
                "accent": "#ff4d4d", "msg_fg": "white",
                "title": "RESULT â FAIL",
                "instr": "Instruction: Please captuee more images with differnt angles."
            },
            "moderate": {
                "accent": "#ffd24d", "msg_fg": "#1a1a1a",
                "title": "RESULT â PARTIAL",
                "instr": "Instruction: Please captuee more images with differnt angles."
            },
            "success": {
                "accent": "#54e07a", "msg_fg": "white",
                "title": "RESULT â SUCCESS",
                "instr": "Instruction: Success. Please proceed to the next item or quit."
            }
        }

        state_border = tk.Frame(instructions_area_parent, bg="#2b2b2b", padx=2, pady=2)
        state_border.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
        state_border.grid_columnconfigure(0, weight=1)

        test_panel = tk.Frame(state_border, bg= "#03202F")
        test_panel.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        test_panel.grid_columnconfigure(0, weight=1)

        # Heading
        tk.Label(
            test_panel,
            text=f"Test Mode â {num_positions} positions Ã {open_cam_count} cameras",
            font=("Arial", 12, "bold"),
            fg="white", bg="#03202F"
        ).grid(row=0, column=0, sticky="ew", pady=(8, 6), padx=8)
        
       
        instruction_lbl = tk.Label(
            test_panel,
            text="...", font=("Arial", 11, "bold"),
            bg="#444", fg="white",
            justify="left", anchor="w",
            padx=10, pady=6
        )
        instruction_lbl.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 6))
        # Traffic Light row
        light_row = tk.Frame(test_panel, bg="#03202F")
        light_row.grid(row=2, column=0, sticky="ew", padx=10, pady=(6, 2))
        tk.Label(light_row, text="Status:", font=("Arial", 10, "bold"), fg="white", bg="#03202F").pack(side="left")
        traffic = TrafficLight(light_row, diameter=22, gap=10, bg="#03202F")
        traffic.pack(side="left", padx=8)
        traffic.set("off")

         # Progress
        prog_var = tk.StringVar(value=f"Position 0 / {num_positions}")
        tk.Label(test_panel, textvariable=prog_var, fg="white", bg="#03202F", font=("Arial", 10)).grid(row=3, column=0, sticky="ew")
        prog = ttk.Progressbar(test_panel, orient="horizontal", mode="determinate", maximum=num_positions)
        prog.grid(row=4, column=0, sticky="ew", padx=12, pady=(2, 8))

        # Tallies
        tally_var = tk.StringVar(value="â Correct: 0   â Wrong: 0   â Missed: 0")
        tk.Label(test_panel, textvariable=tally_var, fg="#E2E8F0", bg="#03202F", font=("Arial", 10)).grid(row=5, column=0, sticky="ew")

        summary_box = tk.Text(test_panel, font=("Arial", 10), bg="#0F1F2A", fg="#E2E8F0",
                          height=8, wrap=tk.WORD, relief="flat", bd=0)
        summary_box.grid(row=6, column=0, sticky="nsew", padx=10, pady=(6, 8))
        summary_box.grid_remove()  # hidden until complete
        test_panel.grid_rowconfigure(6, weight=0)
        
        # Controls
        btn_row = tk.Frame(test_panel, bg="#03202F")
        btn_row.grid(row=6, column=0, sticky="ew", padx=10, pady=(6, 10))
        btn_row.grid_columnconfigure(0, weight=1)
        btn_row.grid_columnconfigure(1, weight=1)

        
        def finish_and_restore():
            # Stop any blinking and restore header + original instructions
            traffic.stop_blink()
            try:
                test_panel.destroy()
                state_border.destroy()
            except Exception:
                pass
            heading.config(
                text=heading_orig["text"],
                bg=heading_orig["bg"],
                fg=heading_orig["fg"],
                bd=heading_orig["bd"],
                relief=heading_orig["relief"]
            )
            try:
                border_frame.grid()
            except Exception:
                pass
        
        tally = {"correct": 0, "wrong": 0, "missed": 0}
        wrong_details = []
        pose_idx = {"i": 0}

        # Decide FINAL result bucket from tallies
        def final_bucket():
            total_samples = num_positions * open_cam_count
            if tally["wrong"] + tally["missed"] == 0 and tally["correct"] > 0:
                return "success"
            if tally["correct"] == 0:
                return "fail"
            # otherwise some mix of right/wrong/missed
            return "moderate"
        
        def apply_final_ui(bucket_key: str, summary_text: str):
            sch = SCHEME[bucket_key]

            # Border color reflects result
            state_border.config(bg=sch["accent"])

            # Heading shows result & we keep it visible
            heading.config(
                text=f"{sch['title']}",
                bg=sch["accent"],
                fg=sch["msg_fg"],
                bd=2,
                relief="solid"
            )

            # Instruction strip text + readable colors
            instruction_lbl.config(
                text=sch["instr"],
                bg=sch["accent"],
                fg=sch["msg_fg"]
            )

            # Blink the traffic light in the result color
            if bucket_key == "fail":
                traffic.start_blink("red")
            elif bucket_key == "moderate":
                traffic.start_blink("yellow")
            else:
                # Success: steady green (spec didnât require blink on success,
               
                traffic.set("green")

            # Show inline summary
            summary_box.grid()
            summary_box.config(state="normal")
            summary_box.delete("1.0", tk.END)
            summary_box.insert(tk.END, summary_text)
            summary_box.config(state="disabled")

        def do_capture():
            i = pose_idx["i"]
            if i >= num_positions:
                return

           
            traffic.stop_blink()
            traffic.set("off")

            frames, preds_per_cam = camera_viewer.capture_all(run_recognition=True)

          
            res = evaluate_batch(gt, preds_per_cam)
            tally["correct"] += res["correct"]
            tally["wrong"]   += res["wrong"]
            tally["missed"]  += res["missed"]
            for cam_idx, labels in res["wrong_examples"]:
                wrong_details.append((i + 1, cam_idx, labels))

         
            pose_idx["i"] += 1
            prog["value"] = pose_idx["i"]
            prog_var.set(f"Position {pose_idx['i']} / {num_positions}")
            tally_var.set(f"â Correct: {tally['correct']}   â Wrong: {tally['wrong']}   â Missed: {tally['missed']}")

            if pose_idx["i"] >= num_positions:
                total_samples = num_positions * open_cam_count
                acc = 100.0 * tally["correct"] / max(1, total_samples)
                summary = (
                  
                    f"Accuracy: {acc:.2f}%\n"
                )
                

                bucket = final_bucket()
                apply_final_ui(bucket, summary)

        capture_btn = tk.Button(
            btn_row, text="Capture position", command=do_capture,
            font=("Arial", 12, "bold"), fg="white", bg="#057224",
            activeforeground="white", activebackground="#04621E", padx=12, pady=8
        )
        capture_btn.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        done_btn = tk.Button(
            btn_row, text="Done", command=finish_and_restore,
            font=("Arial", 12), bg="#444", fg="white",
            activebackground="#333", activeforeground="white", padx=12, pady=8
        )
        done_btn.grid(row=0, column=1, sticky="ew", padx=(6, 0))

    def _clear_training_ui():
       
        for w in thumbnail_frame.winfo_children():
            w.destroy()
        thumb_img_refs.clear()

      
        for k in range(3):
            per_cam_store[k].clear()
        training_crops.clear()

        
        train_btn.grid_remove()
        croped_preview.grid_remove()

    def _render_thumbnails(crops_by_cam, max_size=(100,110), thumbs_per_row=4):
        for w in thumbnail_frame.winfo_children():
            w.destroy()
        thumb_img_refs.clear()

        MAX_THUMBS_PER_CAM = 24
        total_groups = sum(len(groups) for groups in crops_by_cam)

        for cam_col in range(3):
            cell = tk.Frame(thumbnail_frame, bg="#0B2433")
            cell.grid(row=0, column=cam_col, sticky="nsew", padx=8)
            for j in range(thumbs_per_row):
                cell.grid_columnconfigure(j, weight=1)

            tk.Label(cell, text=f"Camera {cam_col+1}",
                    font=("Arial", 10, "bold"), bg="#0B2433", fg="white"
            ).grid(row=0, column=0, columnspan=thumbs_per_row, sticky="w", pady=(0,4))

            capture_groups = crops_by_cam[cam_col] if cam_col < len(crops_by_cam) else []
            if not capture_groups:
                tk.Label(cell, text="No detections", bg="#0B2433", fg="#94A3B8"
                ).grid(row=1, column=0, columnspan=thumbs_per_row, sticky="nw", pady=(2,0))
                continue

            for group_idx, group in enumerate(capture_groups):
                if not group: continue

                # Only display the first image of the group (the raw image)
                img_data, path = group[0]
                
                # Convert numpy array (RGB) to PhotoImage
                h, w = img_data.shape[:2]
                s = min(max_size[0]/w, max_size[1]/h) if w > max_size[0] or h > max_size[1] else 1.0
                if s <= 0: s = 1.0
                nw, nh = max(1, int(w*s)), max(1, int(h*s))
                
                pil_img = Image.fromarray(img_data)
                resized_pil = pil_img.resize((nw, nh), Image.Resampling.LANCZOS)
                imgtk = ImageTk.PhotoImage(resized_pil)
                thumb_img_refs.append(imgtk)

                r = 1 + (group_idx // thumbs_per_row)
                c = group_idx % thumbs_per_row

                tile = tk.Frame(cell, bg="#0B2433", width=nw, height=nh)
                tile.grid(row=r, column=c, padx=3, pady=3, sticky="w")
                tile.grid_propagate(False)

                img_lbl = tk.Label(tile, image=imgtk, bg="#0B2433", bd=0)
                img_lbl.place(x=0, y=0)

                btn = tk.Button(
                    tile, text="ð" if sys.platform.startswith("win") else "Ã",
                    command=lambda ci=cam_col, gi=group_idx: _delete_capture_group(ci, gi),
                    bd=0, relief="flat", cursor="hand2",
                    bg="#D9534F", fg="white", activebackground="#C9302C", activeforeground="white",
                    font=("Arial", 9, "bold"), padx=4, pady=0
                )
                btn.place(relx=1.0, x=-2, y=2, anchor="ne")
                # Force a simple, cross-platform label to avoid garbled glyphs
                btn.config(text="X")
        
        _show_preview()
        train_btn.grid()



    def on_guided_step(step_idx, crops_per_cam, full_frames):
        """Called by the camera worker thread when a guided capture happens.
        This function performs disk I/O immediately, then schedules UI updates
        on the Tk main thread to avoid thread-safety issues in packaged EXEs.
        """
        label_text = name_var.get().strip()
        if not label_text:
            print("[WARN] Guided step triggered without a product label. Skipping save.")
            return

        # Perform saving on this thread; collect results per camera
        results = {0: None, 1: None, 2: None}
        first_saved_path = None
        for cam_i, crops in enumerate(crops_per_cam):
            try:
                if not crops:
                    continue
                best_crop, best_bbox_info = max(crops, key=lambda item: item[0].shape[0]*item[0].shape[1])
                object_bbox_in_crop = best_bbox_info.get("relative_bbox")
                saved_group = generate_and_save_augmentations(label_text, best_crop, object_bbox_in_crop)
                if saved_group:
                    results[cam_i] = saved_group
                    if first_saved_path is None:
                        try:
                            first_saved_path = saved_group[0][1]
                        except Exception:
                            pass
            except Exception as e:
                print(f"[ERROR] Guided save failed for cam {cam_i}: {e}")

        def _apply_results():
            # Apply to UI on the main thread
            any_new = False
            for cam_i, saved_group in results.items():
                if saved_group:
                    per_cam_store[cam_i].append(saved_group)
                    any_new = True
            if any_new:
                _rebuild_training_crops()
                _render_thumbnails(per_cam_store, max_size=(100,110), thumbs_per_row=4)
                _show_preview()
                train_btn.grid()

                # Notify once where files are being saved
                if not hasattr(start_guided_capture, "_notified_first_save"):
                    start_guided_capture._notified_first_save = True
                    try:
                        if first_saved_path:
                            folder = os.path.dirname(first_saved_path)
                            log_debug(f"First save group written to: {folder}")
                            messagebox.showinfo("Images saved", f"Saved images under:\n{folder}")
                    except Exception:
                        pass
            else:
                # Nothing saved; surface a gentle notice once
                print("[WARN] Guided step produced no saved images. Check write permissions and paths.")

        # Marshal UI work onto the Tk thread
        try:
            root.after(0, _apply_results)
        except Exception:
            # If root is already closing, ignore
            pass

    def start_guided_capture():
        if camera_viewer.guide.get("active"):
            return
        label_text = name_var.get().strip()
        if not label_text:
            messagebox.showwarning("Missing product name", "Please look up the product first.")
            return
        # Validate that the detector is attached (the global `yolo` may stay None in packaged builds)
        if getattr(camera_viewer, "yolo_model", None) is None:
            from config_utils import MODEL_PATH as _MODEL_PATH
            messagebox.showerror("Model not loaded", f"YOLO model failed to load. Please check {_MODEL_PATH}")
            return

        # Kick off embedding model warmup in the background so Train is instant
        def _bg_warmup():
            try:
                camera_viewer.set_overlay_message("Preparing training models...")
            except Exception:
                pass
            try:
                warmup_embedding_models()
            finally:
                try:
                    camera_viewer.set_overlay_message("")
                except Exception:
                    pass
        threading.Thread(target=_bg_warmup, daemon=True).start()

        cap_cfg = _GLOBAL_CFG.get("capture", {}) if isinstance(_GLOBAL_CFG.get("capture", {}), dict) else {}
        camera_viewer.guide.update({
            "stable_req": int(cap_cfg.get("stable_req", 8)),
            "auto_delay_ms": int(cap_cfg.get("auto_delay_ms", 3000)),
            "tol": int(cap_cfg.get("tol", 50)),
            "min_novelty": float(cap_cfg.get("min_novelty", 0.15)),
        })
        _clear_training_ui() 
        _show_preview()      

        camera_viewer.set_on_guided_step(on_guided_step)
        yaw_steps = int(cap_cfg.get("yaw_steps", 8))
        diag_per_corner = int(cap_cfg.get("diag_per_corner", 2))
        include_center = bool(cap_cfg.get("include_center", True))
        camera_viewer.start_coverage_guided(yaw_steps=yaw_steps, diag_per_corner=diag_per_corner, include_center=include_center, auto=True)

        # Visually disable the test button during capture
        test_button.config(state="disabled", bg="#888")  
           

    def _rebuild_training_crops():
        training_crops.clear()
        for cam_crop_list in per_cam_store:
            training_crops.extend(cam_crop_list)

    def _delete_capture_group(cam_idx, group_index):
        """Deletes an entire group of captures (raw + augs) and their files."""
        arr = per_cam_store[cam_idx]
        if 0 <= group_index < len(arr):
            group_to_delete = arr[group_index]
            del arr[group_index]
            
            # Delete all associated files from disk
            for _, file_path in group_to_delete:
                try:
                    if os.path.exists(file_path):
                        os.remove(file_path)
                except Exception as e:
                    print(f"[ERROR] Failed to delete file {file_path}: {e}")
            print(f"[INFO] Deleted capture group with {len(group_to_delete)} images.")

        _render_thumbnails(per_cam_store, max_size=(100, 110), thumbs_per_row=4)

  

    two_col_frame = tk.Frame(scroll.content, bg="#074161")
    two_col_frame.grid(row=1, column=0, sticky="nsew", padx=10, pady=10)

    # Right column should absorb the extra width
    two_col_frame.grid_rowconfigure(0, weight=1)
    two_col_frame.grid_columnconfigure(0, weight=0, minsize=420)          
    two_col_frame.grid_columnconfigure(1, weight=1)         

   
    LEFT_WIDTH  = 500   
    LEFT_HEIGHT = 400
    instructions_frame = tk.Frame(two_col_frame, bg="#074161", width=LEFT_WIDTH,height=LEFT_HEIGHT, padx=3, pady=3)
    instructions_frame.grid(row=0, column=0, sticky="nw", padx=5, pady=5)  # <- no 'e' or 's'
    instructions_frame.grid_propagate(False)
    instructions_frame.rowconfigure(1, weight=1)
    instructions_frame.columnconfigure(0, weight=1)
   
    heading = tk.Label(instructions_frame, 
        text = "Instructions to follow...",
        font = ("Arial", 14, "bold"),
        fg = "#074161", bg = "white", anchor="center" )
    
    heading.grid(row=0, column=0, pady=(0, 6), sticky="ew")  

    heading_orig = {
        "text": heading.cget("text"),
        "bg": heading.cget("bg"),
        "fg": heading.cget("fg"),
        "bd": heading.cget("bd"),
        "relief": heading.cget("relief"),
    }

    instructions = [
        ("1. Look Up Your Product",
         "Enter or scan the product's barcode into the 'Barcode' field. Then, click 'Look up product'. The system will find the product's name and display it below."),

        ("2. Clear the Area",
         "Before capturing, make sure only the product you are training is visible to the cameras. Remove any other items from the background to prevent the system from learning incorrect objects."),

        ("3. Capture Training Images",
         "Once the product name is loaded, click 'Capture images'. Follow the on-screen guides to show the product to the cameras from all sides. The system will automatically capture images when the product is held steady in the correct position."),

        ("4. Review and Train",
         "After capturing, you will see thumbnail images. Please review them carefully and delete any bad captures, ensuring only correct images remain. When you are satisfied, click the 'Train' button. The system will learn to recognize this product from the images you provided."),

        ("5. Test the Model",
         "After training is complete, click the 'Test' button. This mode helps you check how well the system learned. Follow the on-screen prompts to capture test positions and see the accuracy results."),

        ("6. Stop or Repeat",
         "Click 'Stop Capture' at any time to cancel the image capture process. You can repeat the training for the same product to add more images or start over with a new product by scanning a new barcode.")
        ] 
    # instructions text INSIDE a colored border frame
    border_frame = tk.Frame(instructions_frame, bg="#ffffff", bd=2, relief="solid")
    border_frame.grid(row=1, column=0, sticky="nsew")  # fill remaining space


    instructions_text = tk.Text(
        border_frame,
        font=("Arial", 12),
        bg="#074161", fg="white",
        height=min(12, len(instructions)*2),  
        wrap=tk.WORD,
        relief="flat", bd=0                   
    )
    instructions_text.pack(fill="both", expand=True, padx=6, pady=6)

    # Add tags for styling the heading and the body text
    instructions_text.tag_configure("heading", font=("Arial", 12, "bold"), spacing1=5, spacing3=5)
    instructions_text.tag_configure("body", font=("Arial", 11), lmargin1=15, lmargin2=15, spacing3=10)

    for heading_text, body_text in instructions:
        instructions_text.insert(tk.END, f"{heading_text}\n", "heading")
        instructions_text.insert(tk.END, f"{body_text}\n", "body")
    instructions_text.config(state=tk.DISABLED)

    instructions_area_parent = instructions_frame
    # RIGHT: buttons column takes remaining width
    btn_frame = tk.Frame(two_col_frame, bg="#03202F")
    btn_frame.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)
    btn_frame.grid_columnconfigure(0, weight=0) # labels
    btn_frame.grid_columnconfigure(1, weight=1) # entry grow
    
    # Buttons below the text
    common_font = ("Arial", 12)
    tk.Label (btn_frame, text="Barcode of the product", font=("Arial", 12, "bold"), fg="#074161", bg="white").grid(row=0, column=0, padx=10, pady=15, sticky="e")
    entry = tk.Entry(btn_frame, font=common_font)
    entry.grid(row=0, column=1, sticky="ew" ,padx=(0, 5))

    lookup_button = tk.Button(btn_frame, width=20,text="Look up product",command=lambda: lookup_product(lookup_button), bg="#057224", fg="#fff",  font=("Arial", 12), padx=10, pady=20)
    lookup_button.grid(row=1, column=0,columnspan=2, padx=(0, 20), pady=(0, 10))

    style = ttk.Style()
    style.configure("Green.TEntry", fieldbackground="green", foreground="white")
    style.configure("Red.TEntry",fieldbackground="red", foreground="red")
    # Readonly entry
    name_var = tk.StringVar()
    tk.Label(btn_frame, text="Name of the product",font=("Arial", 12, "bold"),bg="#fff", fg="#074161" ).grid(row=2, column=0, padx=10, pady=15, sticky="ew")
    result_entry = tk.Entry(btn_frame,font=common_font,state="readonly", textvariable=name_var)
    
    result_entry.grid(row=2, column=1,  sticky="ew", padx=(0, 5))

    # Utility: open the current save folder (or base data dir if no product set)
    def _open_save_folder():
        try:
            label_text = name_var.get().strip()
        except Exception:
            label_text = ""
        base = get_data_dir()
        target = base
        try:
            # Mirror storage logic: training_data/<label>
            tdir = os.path.join(base, (_GLOBAL_CFG.get("storage", {}) or {}).get("image_dir", "training_data"))
            if label_text:
                safe_label = "".join(c for c in label_text if c.isalnum() or c in (' ', '_')).rstrip().replace(' ', '_')
                target = os.path.join(tdir, safe_label)
            else:
                target = tdir
            os.makedirs(target, exist_ok=True)
        except Exception:
            target = base
        try:
            log_debug(f"Open save folder requested: {target}")
        except Exception:
            pass
        try:
            if sys.platform.startswith('win'):
                os.startfile(target)
            elif sys.platform == 'darwin':
                subprocess.Popen(['open', target])
            else:
                subprocess.Popen(['xdg-open', target])
        except Exception as e:
            messagebox.showerror("Open Folder", f"Could not open folder:\n{target}\n\n{e}")
    
    button_row = tk.Frame(btn_frame, bg="#03202F", highlightthickness=0, bd=0, relief="flat")
    button_row.grid(row=3, column=0, columnspan=2, sticky="ew", padx=5, pady=5)
    button_row.grid_columnconfigure(0, weight=1, uniform="btns")
    button_row.grid_columnconfigure(1, weight=1, uniform="btns") 

    # Quick access to where files will be saved
    open_folder_btn = tk.Button(
        btn_frame,
        text="Open Save Folder",
        command=_open_save_folder,
        font=("Arial", 11), bg="#0B5ED7", fg="white",
        activebackground="#0A58CA", activeforeground="white",
        padx=10, pady=6
    )
    open_folder_btn.grid(row=4, column=0, columnspan=2, sticky="ew", padx=10, pady=(6, 4))
    button_row.grid_columnconfigure(2, weight=1, uniform="btns")
    button_row.grid_columnconfigure(3, weight=1, uniform="btns")
    button_row.grid_columnconfigure(4, weight=1, uniform="btns")
    button_row.grid_columnconfigure(5, weight=1, uniform="btns")

    tk.Button(button_row, text="Capture images", font=("Arial", 12, "bold"),activeforeground="white",  # text while pressed/hover
    activebackground="#04621E",bg = "#7BBFDF", fg="#fff", command= start_guided_capture).grid(row=0, column=0, sticky="ew", padx=(0,6))
    
    test_button = tk.Button(button_row, text="Test",font=("Arial", 12, "bold"),  bg = "#654FF5", fg="#fff", command=on_test_start)
    test_button.grid(row=0, column=1, sticky="ew", padx=(6,6))

    tk.Button(button_row, text="View images", font=("Arial", 12, "bold"), bg="#F0AD4E", fg="white", command=lambda: open_database_viewer(name_var.get().strip() or None)).grid(row=0, column=2, sticky="ew", padx=(0,6))
    tk.Button(button_row, text="Open data folder", font=("Arial", 12, "bold"), bg="#0D6EFD", fg="white", command=open_data_folder).grid(row=0, column=5, sticky="ew", padx=(6,0))

    stop_capture_btn = tk.Button(button_row, text="Stop Capture", font=("Arial", 12, "bold"), bg="#D9534F", fg="white", command=lambda: (camera_viewer.stop_guided(), test_button.config(state="normal", bg="#654FF5")))
    stop_capture_btn.grid(row=0, column=3, sticky="ew", padx=(0,6))

    btn_frame.grid_rowconfigure(4, weight=1)  
    
   
    img = Image.open(logo_path)
    resized_img = img.resize((240, 100))
    tk_img = ImageTk.PhotoImage(resized_img)
  

    logo_label = tk.Label(btn_frame, image=tk_img, bg="#fff") 
    logo_label.image = tk_img 
    logo_label.grid(row=5, column=1, columnspan=2, padx=10, pady=10, sticky="nw")
    
    def close_inference_app():
        camera_viewer.stop()
        root.destroy()
        run_inference_app()    # Add the "Run Inference" button
    tk.Button(button_row, text="Run Inference", font=("Arial", 12, "bold"), bg="#28A745", fg="white", command=close_inference_app).grid(row=0, column=4, sticky="ew", padx=(0,0))

    version_lbl = tk.Label(btn_frame, text="version 2.1",
                       font=("Arial", 8), fg="#AAB0B6", bg="#03202F")
    version_lbl.grid(row=6, column=0, columnspan=2, sticky="se", padx=10, pady=6)
    def on_close():
        print("[INFO] Application closing. Shutting down resources...")
        camera_viewer.stop()
        root.destroy()

        
    root.protocol("WM_DELETE_WINDOW", on_close)

    root.mainloop()



if __name__ == "__main__":
    interface()






