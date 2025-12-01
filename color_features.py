import cv2
import numpy as np


DEFAULT_HBINS = 32
DEFAULT_SBINS = 32
H_RANGE = [0, 180]
S_RANGE = [0, 256]


def gray_world(img_bgr: np.ndarray) -> np.ndarray:
    img = img_bgr.astype(np.float32)
    avg = img.mean(axis=(0, 1))
    g = (avg.mean() + 1e-6) / (avg + 1e-6)
    out = np.clip(img * g, 0, 255).astype(np.uint8)
    return out


def hs_hist(img_bgr: np.ndarray, hbins: int = DEFAULT_HBINS, sbins: int = DEFAULT_SBINS,
            mask: np.ndarray | None = None) -> np.ndarray:
    img_bgr = gray_world(img_bgr)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], mask, [hbins, sbins], H_RANGE + S_RANGE)
    hist = cv2.normalize(hist, None, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist.astype(np.float32)


def saturated_mask(img_bgr: np.ndarray, s_min: int = 60, v_min: int = 40) -> np.ndarray:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s = hsv[..., 1]
    v = hsv[..., 2]
    mask = ((s >= s_min) & (v >= v_min)).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask


def label_mask_red_blue(img_bgr: np.ndarray) -> tuple[np.ndarray, dict]:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower_red1 = (0, 60, 40); upper_red1 = (10, 255, 255)
    lower_red2 = (170, 60, 40); upper_red2 = (180, 255, 255)
    mask_red = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)
    lower_blue = (100, 60, 40); upper_blue = (135, 255, 255)
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

    kernel = np.ones((3, 3), np.uint8)
    mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel, iterations=1)
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel, iterations=1)

    counts = {
        "red": int(cv2.countNonZero(mask_red)),
        "blue": int(cv2.countNonZero(mask_blue)),
    }
    return (mask_red | mask_blue), counts


def simple_red_blue_label(counts: dict) -> tuple[str, float]:
    r = float(counts.get("red", 0))
    b = float(counts.get("blue", 0))
    total = r + b
    if total <= 1e-6:
        return "unknown", 0.0
    # Heuristic: Coke ~ mostly red; Pepsi ~ red+blue with notable blue share
    blue_ratio = b / total
    red_ratio = r / total
    if red_ratio > 0.65 and blue_ratio < 0.25:
        return "coke_like", red_ratio
    if blue_ratio > 0.35:
        return "pepsi_like", blue_ratio
    return "unknown", max(red_ratio, blue_ratio)


def dominant_hue_label(hist: np.ndarray) -> tuple[str, float]:
    """From 2D HS hist, derive dominant hue bin label and its share."""
    if hist.ndim != 2:
        return "unknown", 0.0
    h_marg = hist.sum(axis=1)
    total = float(h_marg.sum())
    if total <= 1e-12:
        return "unknown", 0.0
    k = int(np.argmax(h_marg))
    share = float(h_marg[k] / total)
    return f"hue_{k}", share


def hist_to_blob(hist: np.ndarray) -> bytes:
    return np.asarray(hist, dtype=np.float32).reshape(-1).tobytes()


def blob_to_hist(blob: bytes, hbins: int, sbins: int) -> np.ndarray:
    arr = np.frombuffer(blob, dtype=np.float32)
    return arr.reshape((hbins, sbins))
