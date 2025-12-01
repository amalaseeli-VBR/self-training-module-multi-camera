import os
import torch
from PIL import Image
import numpy as np
import faiss
from save_embedding_to_local_db import fetch_embedding_from_db, Save_embedding_to_db
import cv2
from transformers import AutoImageProcessor, AutoModel,CLIPProcessor, CLIPModel
import time
from config_utils import get_data_dir, log_debug
import yaml
from color_features import (
    hs_hist as _hs_hist,
    saturated_mask,
    dominant_hue_label,
    hist_to_blob,
    DEFAULT_HBINS,
    DEFAULT_SBINS,
)
from color_classifier import ColorRefStore, compute_label_ref_from_dir

device = "cpu"

dinov2_processor = None
dinov2_model = None

_CONFIG = {
    "ensemble": {
        "enabled": False,
        "weights": {"dinov2": 1.0, "clip": 1.0},
        "clip_model": "openai/clip-vit-large-patch14",
    },
    "storage": {
        "image_dir": "training_data"
    },
    "color": {
        "enabled": True,
        "hbins": DEFAULT_HBINS,
        "sbins": DEFAULT_SBINS,
        "version": 1
    }
}

def set_config(cfg: dict):
    """Allows the main application to inject the global config and resolves device."""
    global _CONFIG, device
    _CONFIG = cfg
    try:
        # Prefer explicit detector.device from app config; otherwise choose CPU on machines without CUDA
        det = (_CONFIG.get("detector") or {}) if isinstance(_CONFIG.get("detector"), dict) else {}
        dev = str(det.get("device", "cuda" if torch.cuda.is_available() else "cpu")).lower()
        if dev == "cuda" and not torch.cuda.is_available():
            dev = "cpu"
        device = dev
    except Exception:
        device = "cpu"

def _ensure_dinov2():
    global dinov2_processor, dinov2_model
    if dinov2_model is None:
        print("[INFO] Lazily loading DINOv2 model...")
        try:
            models_cfg = (_CONFIG.get("models") or {}) if isinstance(_CONFIG.get("models"), dict) else {}
            local_dir = models_cfg.get("dinov2_local_dir")
            model_id = local_dir if (local_dir and os.path.exists(local_dir)) else "facebook/dinov2-base"
            # Force local load to avoid network and meta tensors; keep on CPU first
            dinov2_processor = AutoImageProcessor.from_pretrained(
                model_id, use_fast=True, local_files_only=True
            )
            dinov2_model = AutoModel.from_pretrained(
                model_id, local_files_only=True, low_cpu_mem_usage=False, device_map=None
            )
            # Move to requested device safely; fall back to CPU on failure
            try:
                dinov2_model = dinov2_model.to(device)
            except Exception:
                dinov2_model = dinov2_model.to("cpu")
        except Exception as e:
            raise RuntimeError(
                f"Failed to load DINOv2 model. Ensure local folder '{model_id}' exists or internet access is available. {e}"
            )

_clip = {"proc": None, "model": None}
def _ensure_clip():
    if _clip["model"] is None:
        try:
            models_cfg = (_CONFIG.get("models") or {}) if isinstance(_CONFIG.get("models"), dict) else {}
            local_dir = models_cfg.get("clip_local_dir")
            # Fallback to configured model name or default
            default_name = (_CONFIG.get("ensemble") or {}).get("clip_model", "openai/clip-vit-large-patch14")
            name = local_dir if (local_dir and os.path.exists(local_dir)) else default_name
            _clip["proc"]  = CLIPProcessor.from_pretrained(name, use_fast=True, local_files_only=True)
            model = CLIPModel.from_pretrained(name, local_files_only=True, low_cpu_mem_usage=False, device_map=None)
            try:
                _clip["model"] = model.to(device)
            except Exception:
                _clip["model"] = model.to("cpu")
        except Exception as e:
            raise RuntimeError(
                f"Failed to load CLIP model '{name}'. Ensure local folder exists or internet access is available. {e}"
            )


_prototype_cache = {}
_faiss_index_clip = None
_faiss_labels_clip = None
_faiss_index_combo = None
_faiss_labels_combo = None
_index_dirty = True


def _l2n(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x) + eps)


def _dinov2_emb(image):
    _ensure_dinov2()
    with torch.no_grad():
        inp = dinov2_processor(images=image, return_tensors="pt").to(device)
        out = dinov2_model(**inp)
        # last_hidden_state is always 3D: (batch_size, num_patches, hidden_size)
        embs = out.last_hidden_state
        # Average across the patch dimension to get one vector per image
        embs = embs.mean(dim=1)
        
        embs_np = embs.detach().cpu().numpy().astype(np.float32)

    # Normalize each embedding in the batch
    if embs_np.ndim > 1:
        faiss.normalize_L2(embs_np)
        return embs_np
    return _l2n(embs_np)

def _clip_emb(image):
    _ensure_clip()
    with torch.no_grad():
        inp = _clip["proc"](images=image, return_tensors="pt").to(device)
        feats = _clip["model"].get_image_features(**inp)  # [N, D]
        embs_np = feats.detach().cpu().numpy().astype(np.float32)
    
    # Normalize each embedding in the batch
    if embs_np.ndim > 1:
        faiss.normalize_L2(embs_np)
        return embs_np
    return _l2n(embs_np)

def warmup_embedding_models():
    """Ensure DINOv2 and CLIP models are loaded (GPU if available).
    Returns True on success, False if any model failed to load.
    """
    try:
        _ensure_dinov2()
        _ensure_clip()
        return True
    except Exception as e:
        # Print concise diagnostics, but keep app running on the other model when possible
        print(f"[WARN] Warmup failed: {e}")
        return False

def get_embedding(image):
    """
    Generates a combined embedding for a single image or a batch of images.
    - image: A single image (PIL/Numpy) or a list of images.
    """
    is_batch = isinstance(image, list)
    
    # If it's a single BGR numpy array, convert it. If it's a batch, assume they are RGB.
    if not is_batch and isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    din = _dinov2_emb(image)
    clp = _clip_emb(image)
    w = _CONFIG["ensemble"]["weights"]
    
    din_w = w["dinov2"] * din
    clp_w = w["clip"] * clp
    combo = np.concatenate([din_w, clp_w], axis=-1).astype(np.float32)
    
    # The sub-embeddings are already normalized, so the final combo just needs normalization.
    if combo.ndim > 1:
        faiss.normalize_L2(combo)
        return combo
    return _l2n(combo)

def build_faiss_index(all_embeddings):
    labels_list = []
    emb_list = []
    for label, emb_group in all_embeddings.items():
        for emb in emb_group:
            emb = np.array(emb).flatten()
            emb_list.append(_l2n(emb))
            labels_list.append(label)

    if not emb_list:
        return None, None
    
    embeddings_matrix = np.vstack(emb_list).astype('float32')

    faiss.normalize_L2(embeddings_matrix)

    index = faiss.IndexFlatIP(embeddings_matrix.shape[1])  
    index.add(embeddings_matrix)

    return index, labels_list


def _ensure_index():
    global _faiss_index_clip, _faiss_labels_clip, _faiss_index_combo, _faiss_labels_combo, _index_dirty
    if _index_dirty:
        print("[INFO] Re-building Faiss index from DB...")
        all_embeddings = fetch_embedding_from_db()

        clip_embeddings = {}
        combo_embeddings = {}

        if all_embeddings:
            _ensure_dinov2()
            d_dino = dinov2_model.config.hidden_size
            _ensure_clip()
            d_clip = _clip["model"].config.projection_dim
            expected_len = d_dino + d_clip

            for label, embs in all_embeddings.items():
                clip_embeddings[label] = []
                combo_embeddings[label] = []
                for combo_emb in embs:
                    if combo_emb.shape[0] != expected_len:
                        print(f"[WARN] Skipping legacy embedding for '{label}' with incorrect length "
                              f"({combo_emb.shape[0]} vs expected {expected_len}). "
                              "Consider clearing the database table if this persists.")
                        continue
                    clip_part = combo_emb[-d_clip:]
                    clip_embeddings[label].append(_l2n(clip_part))
                    combo_embeddings[label].append(combo_emb) # Already normalized

        if clip_embeddings and any(clip_embeddings.values()):
            _faiss_index_clip, _faiss_labels_clip = build_faiss_index(clip_embeddings)
            print(f"[INFO] Faiss CLIP index built with {_faiss_index_clip.ntotal} vectors.")
        
        if combo_embeddings and any(combo_embeddings.values()):
            _faiss_index_combo, _faiss_labels_combo = build_faiss_index(combo_embeddings)
            print(f"[INFO] Faiss Combo index built with {_faiss_index_combo.ntotal} vectors.")

        if not all_embeddings:
            print("[INFO] No embeddings in DB to build index.")
        _index_dirty = False

def find_topk_labels(embedding, k=None, threshold=None, model_type="combo"):
    """
    Returns the top-k classes with their average similarity scores, without
    applying acceptance thresholds by default. Thresholding should be decided
    by the caller (e.g., confirm bands, margin checks).

    Args:
        embedding (np.ndarray): Query vector.
        k (int): Number of neighbors to retrieve (per-vector). If None, defaults to 5.
        threshold (float|None): If provided, filters out neighbors below this similarity.
                                 If None, no filtering is applied here.
        model_type (str): "clip" or "combo" to choose the FAISS index.
    """
    _ensure_index()

    if model_type == "clip":
        index, labels = _faiss_index_clip, _faiss_labels_clip
    else:
        index, labels = _faiss_index_combo, _faiss_labels_combo

    if index is None:
        return []

    # Keep default small and let callers pass their desired k
    k = 5 if k is None else int(k)

    q = _l2n(embedding).reshape(1, -1)
    D, I = index.search(q, max(1, k))

    # Collect raw neighbors; apply optional threshold filter only if explicitly passed
    raw_results = []
    for sim, idx in zip(D[0], I[0]):
        if idx < 0:
            continue
        if threshold is not None and float(sim) < float(threshold):
            continue
        raw_results.append((labels[idx], float(sim)))

    if not raw_results:
        return []

    from collections import defaultdict
    scores_by_label = defaultdict(list)
    for label, score in raw_results:
        scores_by_label[label].append(score)

    class_scores = []
    for label, scores in scores_by_label.items():
        avg_score = sum(scores) / len(scores)
        class_scores.append({"label": label, "score": avg_score})

    return sorted(class_scores, key=lambda x: x["score"], reverse=True)

# ---- Color reference cache + fusion helpers (runtime) ----
_COLOR_REFS = None
_COLOR_REFS_META = (None, None, None)  # (hbins, sbins, version)

def _ensure_color_refs():
    global _COLOR_REFS, _COLOR_REFS_META
    c = _CONFIG.get("color", {})
    hbins = int(c.get("hbins", DEFAULT_HBINS))
    sbins = int(c.get("sbins", DEFAULT_SBINS))
    ver = int(c.get("version", 1))
    if _COLOR_REFS is not None and _COLOR_REFS_META == (hbins, sbins, ver):
        return _COLOR_REFS
    try:
        store = ColorRefStore()
        refs = store.load_refs(hbins, sbins, ver)
    except Exception:
        refs = {}
    _COLOR_REFS = refs if refs else {}
    _COLOR_REFS_META = (hbins, sbins, ver)
    return _COLOR_REFS

def _color_similarity_scores(img_bgr):
    refs = _ensure_color_refs()
    if not refs:
        return {}
    c = _CONFIG.get("color", {})
    hbins = int(c.get("hbins", DEFAULT_HBINS))
    sbins = int(c.get("sbins", DEFAULT_SBINS))
    # Allow thresholds to be tuned in config for darker scenes or glossy packaging
    s_min = int(c.get("s_min", 55))
    v_min = int(c.get("v_min", 30))
    mask = saturated_mask(img_bgr, s_min=s_min, v_min=v_min)
    q = _hs_hist(img_bgr, hbins=hbins, sbins=sbins, mask=mask)
    scores = {}
    for lbl, ref in refs.items():
        try:
            d = cv2.compareHist(ref, q, cv2.HISTCMP_BHATTACHARYYA)
            sim = max(0.0, 1.0 - float(d))  # convert distance to similarity
            scores[lbl] = sim
        except Exception:
            continue
    return scores

def _fusion_weight():
    r = _CONFIG.get("retrieval", {})
    cf = r.get("color_fusion", {}) if isinstance(r.get("color_fusion", {}), dict) else {}
    try:
        w = float(cf.get("weight", 0.50))
    except Exception:
        w = 0.50
    return min(1.0, max(0.0, w))

def _fusion_enabled():
    r = _CONFIG.get("retrieval", {})
    cf = r.get("color_fusion", {}) if isinstance(r.get("color_fusion", {}), dict) else {}
    return bool(cf.get("enabled", True))

def _fusion_gate_params():
    """Color gating parameters to suppress obvious color mismatches.
    - min_sim: if the top candidate has color similarity below this, consider others
    - delta: require an alternative to exceed top color by at least this margin
    """
    r = _CONFIG.get("retrieval", {})
    cf = r.get("color_fusion", {}) if isinstance(r.get("color_fusion", {}), dict) else {}
    try:
        min_sim = float(cf.get("min_sim", 0.25))
    except Exception:
        min_sim = 0.25
    try:
        delta = float(cf.get("delta", 0.15))
    except Exception:
        delta = 0.15
    return min_sim, delta

def find_topk_labels_with_color(embedding, image_bgr, k=None, threshold=None, model_type="combo"):
    """Embedding search with color fusion re-ranking (if refs available)."""
    base = find_topk_labels(embedding, k=k, threshold=threshold, model_type=model_type)
    if not base or not _fusion_enabled():
        return base
    color_scores = _color_similarity_scores(image_bgr)
    if not color_scores:
        return base
    w = _fusion_weight()
    fused = []
    for item in base:
        lbl = item.get("label")
        emb = float(item.get("score", 0.0))
        col = float(color_scores.get(lbl, 0.0))
        score = w * emb + (1.0 - w) * col
        fused.append({"label": lbl, "score": score, "embed": emb, "color": col})
    fused.sort(key=lambda x: x["score"], reverse=True)

    # Apply a simple color gate: if the top candidate has very poor color
    # similarity but another candidate is much better in color (by delta),
    # and has a comparable embedding score, prefer the color-consistent one.
    try:
        if len(fused) >= 2:
            min_sim, delta = _fusion_gate_params()
            top = fused[0]
            sec = max(fused[1:], key=lambda x: x.get("color", 0.0))
            if top.get("color", 0.0) < min_sim and (sec.get("color", 0.0) - top.get("color", 0.0)) >= delta:
                if (top.get("embed", 0.0) - sec.get("embed", 0.0)) <= 0.08:
                    fused.sort(key=lambda x: (x.get("color",0.0), x.get("embed",0.0)), reverse=True)
    except Exception:
        pass
    return fused

def invalidate_faiss_index():
    global _index_dirty
    _index_dirty = True

def rebuild_faiss_index_now():
    """Force immediate rebuild of FAISS indices from the database.
    Safe to call after training so recognition uses fresh prototypes immediately."""
    global _index_dirty
    try:
        _index_dirty = True
        _ensure_dinov2()
        _ensure_clip()
        _ensure_index()
        return True
    except Exception as e:
        print(f"[ERROR] Rebuilding FAISS index failed: {e}")
        return False

class ImageAugmentor:
    """A helper class to apply a chain of realistic augmentations."""
    def __init__(self, image_rgb, object_bbox=None):
        self.image = image_rgb
        self.object_bbox = object_bbox # Bbox of the object within image_rgb

    def _rotate(self, deg):
        h, w = self.image.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
        return cv2.warpAffine(self.image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    def _gamma(self, gamma):
        inv = 1.0 / max(gamma, 1e-6)
        table = (np.arange(256) / 255.0) ** inv * 255.0
        table = np.clip(table, 0, 255).astype("uint8")
        return cv2.LUT(self.image, table)

    def _perspective_skew(self, strength=0.08):
        h, w = self.image.shape[:2]
        dx, dy = strength * w, strength * h
        pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        # Apply random small shifts to corners
        pts2 = np.float32([
            [np.random.uniform(-dx, dx), np.random.uniform(-dy, dy)],
            [w - np.random.uniform(-dx, dx), np.random.uniform(-dy, dy)],
            [np.random.uniform(-dx, dx), h - np.random.uniform(-dy, dy)],
            [w - np.random.uniform(-dx, dx), h - np.random.uniform(-dy, dy)]
        ])
        M = cv2.getPerspectiveTransform(pts1, pts2)
        return cv2.warpPerspective(self.image, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    def _add_noise(self, mean=0.0, std_dev=10.0):
        img = self.image.astype(np.float32)
        noise = np.random.normal(mean, std_dev, img.shape).astype(np.float32)
        out = img + noise
        return np.clip(out, 0, 255).astype(np.uint8)

    def _motion_blur(self, size=7):
        kernel = np.zeros((size, size))
        kernel[int((size-1)/2), :] = np.ones(size)
        kernel = kernel / size
        return cv2.filter2D(self.image, -1, kernel)

    def _cutout(self, size_ratio=0.15):
        img = self.image.copy()
        h, w = img.shape[:2]

        # If we know where the object is, place the cutout on it.
        if self.object_bbox:
            obj_x1, obj_y1, obj_x2, obj_y2 = self.object_bbox
            obj_h, obj_w = obj_y2 - obj_y1, obj_x2 - obj_x1
            cut_h, cut_w = int(obj_h * size_ratio), int(obj_w * size_ratio)
            # Randomly place the cutout's top-left corner within the object's area
            y = np.random.randint(obj_y1, max(obj_y1 + 1, obj_y2 - cut_h))
            x = np.random.randint(obj_x1, max(obj_x1 + 1, obj_x2 - cut_w))
        else: # Fallback to random placement if no bbox is provided
            cut_h, cut_w = int(h * size_ratio), int(w * size_ratio)
            y = np.random.randint(0, max(1, h - cut_h))
            x = np.random.randint(0, max(1, w - cut_w))

        img[y:y+cut_h, x:x+cut_w] = (128, 128, 128)
        return img 

    def _zoom(self, factor):
        """Zooms into or out of the image center."""
        h, w = self.image.shape[:2]
        # Create a transformation matrix for zooming
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, factor)
        # Apply the zoom
        zoomed = cv2.warpAffine(self.image, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        return zoomed

    def _color_jitter(self, hue=10, sat=0.2):
        hsv = cv2.cvtColor(self.image, cv2.COLOR_RGB2HSV)
        hsv = hsv.astype(np.float32)
        hsv[...,0] = (hsv[...,0] + np.random.uniform(-hue, hue)) % 180
        hsv[...,1] = np.clip(hsv[...,1] * np.random.uniform(1-sat, 1+sat), 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    def generate_augmentations(self):
        """Generate a list of augmented images (configurable)."""
        # Read augmentation config with sensible, lighter defaults
        cfg = _CONFIG.get("augmentations", {}) if isinstance(_CONFIG.get("augmentations", {}), dict) else {}
        use = lambda k, d=True: bool(cfg.get(k, d))

        augmentations = [("raw", self.image)]

        if use("gamma", True):
            augmentations.extend([
                ("gamma_1.3", self._gamma(1.3)),
                ("gamma_0.7", self._gamma(0.7)),
            ])
        if use("rotate", True):
            augmentations.extend([
                ("rotate_10", self._rotate(10)),
                ("rotate_-10", self._rotate(-10)),
            ])
        if use("skew", False):
            augmentations.append(("skew_0.06", self._perspective_skew(0.06)))
        if use("noise", False):
            augmentations.append(("noise_10.0", self._add_noise(0.0, 10.0)))
        if use("blur", False):
            augmentations.append(("blur_5", self._motion_blur(5)))
        if use("cutout", True):
            augmentations.append(("cutout_0.12", self._cutout(0.12)))
        if use("zoom", True):
            augmentations.extend([
                ("zoom_1.10", self._zoom(1.10)),
                ("zoom_0.90", self._zoom(0.90)),
            ])
        if use("color_jitter", True):
            augmentations.append(("color_jitter", self._color_jitter()))

        if use("flip", True):
            flipped = cv2.flip(self.image, 1)
            flipped_aug = ImageAugmentor(flipped, self.object_bbox)
            augmentations.extend([
                ("flipped_raw", flipped),
            ])
            if use("flip_gamma", False):
                augmentations.append(("flipped_gamma_1.2", flipped_aug._gamma(1.2)))
            if use("flip_rotate", False):
                augmentations.append(("flipped_rotate_7", flipped_aug._rotate(7)))
            if use("flip_zoom", False):
                augmentations.append(("flipped_zoom_1.1", flipped_aug._zoom(1.1)))

        return augmentations

def _get_image_storage_path(label):
    """Return a writable per-label folder, creating it if needed.
    Tries AppData first, then EXE folder, then CWD.
    """
    training_data_folder_name = _CONFIG.get("storage", {}).get("image_dir", "training_data")

    # Candidate bases: AppData, EXE dir (if frozen), CWD
    bases = []
    try:
        bases.append(get_data_dir())
    except Exception:
        pass
    try:
        import sys as _sys, os as _os
        if getattr(_sys, "frozen", False):
            bases.append(_os.path.dirname(_sys.executable))
    except Exception:
        pass
    bases.append(os.getcwd())

    safe_label = "".join(c for c in label if c.isalnum() or c in (' ', '_')).rstrip().replace(' ', '_')

    for base in bases:
        try:
            base_dir = os.path.join(base, training_data_folder_name)
            full_path = os.path.join(base_dir, safe_label)
            os.makedirs(full_path, exist_ok=True)
            log_debug(f"Using storage base: {base} -> {full_path}")
            return full_path
        except Exception as e:
            print(f"[WARN] Failed to use base '{base}' for storage: {e}")
            log_debug(f"Failed to use base '{base}' for storage: {e}")
            continue
    print("[ERROR] Could not create a writable image storage directory in any known location.")
    log_debug("ERROR: Could not create writable storage dir")
    return None

def save_raw_capture(label, image_bgr):
    """Saves a single raw captured image to a staging area for review."""
    product_path = _get_image_storage_path(label)
    if not product_path:
        print(f"[ERROR] Could not get storage path for label '{label}'")
        return None

    try:
        # Create a specific subfolder for pre-training captures
        raw_captures_dir = os.path.join(product_path, "raw_captures")
        os.makedirs(raw_captures_dir, exist_ok=True)

        capture_ts = str(int(time.time()))
        img_filename = f"{capture_ts}.jpg"
        img_filepath = os.path.join(raw_captures_dir, img_filename)

        cv2.imwrite(img_filepath, image_bgr)
        return img_filepath
    except Exception as e:
        print(f"[ERROR] Could not save raw capture for '{label}': {e}")
        return None

def generate_and_save_augmentations(label, image_bgr, object_bbox_in_image=None):
    """
    Generates augmentations for an image, saves them all to disk,
    and returns a list of tuples containing (image_data, file_path).
    """
    product_path = _get_image_storage_path(label)
    if not product_path:
        print("[ERROR] Cannot get storage path, aborting augmentation generation.")
        return []

    # Use nanoseconds for the timestamp to ensure uniqueness for rapid captures
    capture_ts = str(time.time_ns())
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    # Pass the relative object bbox to the augmentor
    augmentor = ImageAugmentor(image, object_bbox_in_image)
    augmentations_to_process = augmentor.generate_augmentations()
    
    saved_files_with_data = []

    for aug_name, aug_img_rgb in augmentations_to_process:
        if aug_name == "raw":
            subfolder = "raw"
            img_filename = f"{capture_ts}.jpg"
        else:
            aug_type = aug_name.split('_')[0]
            subfolder = os.path.join("augmented", f"{capture_ts}_{aug_type}")
            img_filename = f"{aug_name}.jpg"

        save_dir = os.path.join(product_path, subfolder)
        os.makedirs(save_dir, exist_ok=True)
        
        img_filepath = os.path.join(save_dir, img_filename)
        try:
            cv2.imwrite(img_filepath, cv2.cvtColor(aug_img_rgb, cv2.COLOR_RGB2BGR))
            saved_files_with_data.append((aug_img_rgb, img_filepath))
            log_debug(f"Saved image: {img_filepath}")
        except Exception as e:
            print(f"[ERROR] Failed to write image {img_filepath}: {e}")
            log_debug(f"ERROR writing image {img_filepath}: {e}")

    return saved_files_with_data

def save_embeddings_for_saved_images(label, image_paths, progress_cb=None, batch_size=64):
    """
    Takes a list of image file paths, generates an embedding for each,
    and saves it to the database. Supports optional progress callbacks.

    progress_cb: callable(done:int, total:int, stage:str)
        - stage is one of {"embed", "save"}
    batch_size: images per embedding batch
    """

    _ensure_clip(); _ensure_dinov2()

    # Auto-tune batch size based on device availability for better throughput/latency
    try:
        import torch  # type: ignore
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            eff_bs = max(32, int(batch_size))
        else:
            eff_bs = min(16, int(batch_size))
    except Exception:
        eff_bs = min(16, int(batch_size))

    total = len(image_paths)
    done = 0
    embeddings_to_save = []

    color_cfg = _CONFIG.get("color", {})
    color_enabled = bool(color_cfg.get("enabled", True))
    hbins = int(color_cfg.get("hbins", DEFAULT_HBINS))
    sbins = int(color_cfg.get("sbins", DEFAULT_SBINS))
    hist_ver = int(color_cfg.get("version", 1))

    # --- Process in batches for responsiveness ---
    try:
        for start in range(0, total, eff_bs):
            paths_chunk = image_paths[start:start + eff_bs]
            images_to_process = []
            valid_image_paths = []
            bgr_cache = []  # keep BGR for color features

            # Load images (chunk)
            for img_path in paths_chunk:
                try:
                    img_bgr = cv2.imread(img_path)
                    if img_bgr is None:
                        print(f"[WARN] Could not read image for embedding: {img_path}")
                        continue
                    images_to_process.append(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
                    valid_image_paths.append(img_path)
                    bgr_cache.append(img_bgr)
                except Exception as e:
                    print(f"[WARN] Failed to load image {img_path} for embedding: {e}")

            if not images_to_process:
                # Nothing valid in this chunk
                done += len(paths_chunk)
                if progress_cb:
                    try:
                        progress_cb(done, total, stage="embed")
                    except Exception:
                        pass
                continue

            # Embed this chunk
            batch_embeddings = get_embedding(images_to_process)
            for i, emb in enumerate(batch_embeddings):
                if color_enabled:
                    img_bgr = bgr_cache[i]
                    mask = saturated_mask(img_bgr)
                    hist = _hs_hist(img_bgr, hbins=hbins, sbins=sbins, mask=mask)
                    color_label, color_score = dominant_hue_label(hist)
                    color_blob = hist_to_blob(hist)
                    row = (
                        label,
                        emb.astype(np.float32),
                        valid_image_paths[i],
                        color_label,
                        float(color_score),
                        color_blob,
                        hbins,
                        sbins,
                        hist_ver,
                    )
                else:
                    row = (label, emb.astype(np.float32), valid_image_paths[i])
                embeddings_to_save.append(row)

            done += len(paths_chunk)
            if progress_cb:
                try:
                    progress_cb(min(done, total), total, stage="embed")
                except Exception:
                    pass

    except Exception as e:
        print(f"[ERROR] A failure occurred during batch embedding generation: {e}")
        raise  # Re-raise the exception so the UI thread can catch it

    if not embeddings_to_save:
        print("[INFO] No embeddings were generated, nothing to save.")
        return

    # --- Saving ---
    try:
        if progress_cb:
            try:
                progress_cb(total, total, stage="save")
            except Exception:
                pass
        print(f"[INFO] Generated {len(embeddings_to_save)} embeddings for '{label}'. Now saving to DB...")
        success = Save_embedding_to_db(embeddings_to_save)
        if not success:
            raise Exception("Failed to save embeddings to the database. Check console for details.")
        print(f"[INFO] Successfully saved {len(embeddings_to_save)} embeddings to the database.")
        # Also update the color reference for this label so fusion is immediately accurate
        try:
            color_cfg = _CONFIG.get("color", {})
            hbins = int(color_cfg.get("hbins", DEFAULT_HBINS))
            sbins = int(color_cfg.get("sbins", DEFAULT_SBINS))
            hist_ver = int(color_cfg.get("version", 1))
            # Compute from the on-disk training images
            label_dir = _get_image_storage_path(label)
            if label_dir:
                ref_hist, n_samples = compute_label_ref_from_dir(label, label_dir, hbins, sbins, use_mask=True)
                ColorRefStore().upsert(label, ref_hist, hbins, sbins, hist_ver, n_samples)
                print(f"[INFO] Updated color ref for '{label}' with n={n_samples} samples.")
        except Exception as e:
            print(f"[WARN] Could not update color refs for '{label}': {e}")
    except Exception as e:
        # This will catch both connection errors from Save_embedding_to_db and the explicit raise above.
        print(f"[ERROR] Database operation failed: {e}")
        raise Exception(f"Database operation failed: {e}") from e
