# deepguardian/deepguardian/src/utils/image.py
from __future__ import annotations
import cv2
import numpy as np
from mtcnn.mtcnn import MTCNN

_detector = None
def _get_detector():
    global _detector
    if _detector is None:
        _detector = MTCNN()
    return _detector

def _best_face(rgb, conf_th=0.85):
    det = _get_detector().detect_faces(rgb)
    if not det:
        return None
    best = max(det, key=lambda r: r.get("confidence", 0))
    if best.get("confidence", 0) < conf_th:
        return None
    x,y,w,h = best["box"]
    x = max(0, x); y = max(0, y)
    return (x, y, w, h)

def _crop_with_margin(rgb, box, margin=0.22):
    x,y,w,h = box
    x2, y2 = x+w, y+h
    mx = int(w*margin); my = int(h*margin)
    x = max(0, x-mx); y = max(0, y-my)
    x2 = min(rgb.shape[1], x2+mx); y2 = min(rgb.shape[0], y2+my)
    crop = rgb[y:y2, x:x2]
    return crop if crop.size else None

def load_and_preprocess_image(path: str, target_size=(256, 256), mode:str="auto", face_conf_th:float=0.85) -> np.ndarray:
    """
    mode: "auto" (rostro si hay, si no imagen completa), "face" (forzar rostro), "general" (imagen completa)
    """
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"No se pudo abrir la imagen: {path}")
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    roi = rgb
    if mode in ("auto", "face"):
        box = _best_face(rgb, conf_th=face_conf_th)
        if box is not None:
            roi = _crop_with_margin(rgb, box, margin=0.22)
        elif mode == "face":
            # si forzaste rostro pero no hay, caemos a imagen completa (o podrías lanzar excepción)
            roi = rgb

    roi = cv2.resize(roi, target_size, interpolation=cv2.INTER_AREA)
    x = roi.astype(np.float32) / 255.0
    return x
