from __future__ import annotations
import cv2
import numpy as np
from typing import Iterator, Tuple

def sample_video_frames(path: str, fps: int = 2, target_size=(256, 256)) -> Iterator[Tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"No se pudo abrir el video: {path}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(int(round(native_fps / max(fps, 1))), 1)

    idx = 0
    out_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, target_size, interpolation=cv2.INTER_AREA)
            x = rgb.astype(np.float32) / 255.0
            yield out_idx, x
            out_idx += 1
        idx += 1
    cap.release()