import os
import sys
import yaml

APP_NAME = "STMH"


def resource_path(rel_path: str) -> str:
    """
    Get the absolute path to a resource, works for dev and for PyInstaller.
    This is for read-only files packaged with the application.
    """
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return os.path.join(sys._MEIPASS, rel_path)
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), rel_path)


def get_data_dir() -> str:
    """
    Returns a writable directory for user data (e.g., roi.yaml).
    In a packaged app, prefers user-specific config/data folders. Falls back
    gracefully if APPDATA or permissions are unavailable.
    """
    # Development: use the script directory
    if not getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(__file__))

    # Frozen executable: probe multiple writable candidates
    candidates = []
    if sys.platform == "win32":
        # Prefer Roaming, then Local AppData
        for env in ("APPDATA", "LOCALAPPDATA"):
            base = os.getenv(env)
            if base:
                candidates.append(os.path.join(base, APP_NAME))
        # Conservative fallbacks under user home
        home = os.path.expanduser("~")
        candidates.append(os.path.join(home, "AppData", "Roaming", APP_NAME))
        candidates.append(os.path.join(home, ".config", APP_NAME))
    else:
        xdg = os.getenv("XDG_CONFIG_HOME")
        if xdg:
            candidates.append(os.path.join(xdg, APP_NAME))
        candidates.append(os.path.join(os.path.expanduser("~"), ".config", APP_NAME))

    # Last-resort: current working directory under a subfolder
    try:
        candidates.append(os.path.join(os.getcwd(), APP_NAME))
    except Exception:
        pass

    for path in candidates:
        try:
            os.makedirs(path, exist_ok=True)
            return path
        except Exception:
            continue

    # Absolute last fallback: exe directory (may be read-only)
    try:
        exe_dir = os.path.dirname(sys.executable)
        fallback = os.path.join(exe_dir, APP_NAME)
        os.makedirs(fallback, exist_ok=True)
        return fallback
    except Exception:
        # If everything fails, return CWD (best-effort)
        return os.getcwd()


LOGO_PATH = resource_path(os.path.join("logo", "VBR_logo.png"))
MODEL_PATH = resource_path(os.path.join("models", "best.pt"))
# Primary app configuration file (renamed from config.yaml)
CONFIG_PATH = resource_path('self_training_config.yaml')


DATA_DIR = get_data_dir()
ROI_PATH = os.path.join(DATA_DIR, "roi.yaml")


def log_debug(msg: str):
    """Append a debug line to a session log in the writable data dir.
    Safe no-op on any error. Intended to help diagnose EXE path issues.
    """
    try:
        path = os.path.join(get_data_dir(), "stmh.log")
        with open(path, "a", encoding="utf-8") as f:
            from datetime import datetime
            f.write(f"[{datetime.now().isoformat(timespec='seconds')}] {msg}\n")
    except Exception:
        pass


def load_global_cfg():
    """
    Loads configuration by merging hardcoded defaults with settings from
    self_training_config.yaml (if present).
    """

    cfg = {
        "detector": {"imgsz": 384, "conf": 0.45, "iou": 0.35},
        "capture": {"padding_percent": 0.15},
        "realtime": {
            "detector_interval": 3,
            "embed_every_n_frames": 3,
            "confirm_band": [0.70, 0.85],
            "tracker_min_hits": 2,
        },
        "ensemble": {
            "weights": {"dinov2": 1.0, "clip": 1.0},
            "mode": "confirm",
            "clip_model": "openai/clip-vit-large-patch14",
        },
        "retrieval": {
            "clip_threshold": 0.85,
            "combo_threshold": 0.82,
            "top_k": 3,
        },
        "camera_orientation": {},
        "viewer": {"fit_mode": "cover"}
    }
    # Try multiple candidate locations so packaged .exe can load external YAML
    candidates = [CONFIG_PATH]
    try:
        if getattr(sys, "frozen", False):
            exe_dir = os.path.dirname(sys.executable)
            candidates.append(os.path.join(exe_dir, "self_training_config.yaml"))
        candidates.append(os.path.join(os.getcwd(), "self_training_config.yaml"))
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "self_training_config.yaml"))
    except Exception:
        pass

    for path in candidates:
        try:
            with open(path, "r") as f:
                y = yaml.safe_load(f) or {}
                for k, v in y.items():
                    if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                        cfg[k].update({kk: vv for kk, vv in v.items() if vv is not None})
                    elif v is not None:
                        cfg[k] = v
            break
        except FileNotFoundError:
            continue
        except Exception:
            # On parse or other errors, keep defaults and try next
            continue
    return cfg


def load_roi_from_config():
    """Loads ROI from roi.yaml. Returns None if not found."""
    try:
        with open(ROI_PATH, 'r') as f:
            config = yaml.safe_load(f)
            if config and 'rois' in config and isinstance(config['rois'], dict):
                # Convert keys to int and values to tuples for consistency
                return {int(k): tuple(v) for k, v in config['rois'].items()}
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return None
    return None


def save_rois_to_config(rois):
    """Saves the dictionary of ROIs to roi.yaml."""
    try:
        try:
            with open(ROI_PATH, 'r') as f:
                config = yaml.safe_load(f) or {}
        except FileNotFoundError:
            config = {}
        config['rois'] = {k: list(v) for k, v in rois.items()}
        with open(ROI_PATH, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
    except Exception as e:
        print(f"[ERROR] Could not save ROIs to config: {e}")
