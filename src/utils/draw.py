from __future__ import annotations
import numpy as np
import cv2

def overlay_probability(img_rgb: np.ndarray, prob_fake: float) -> np.ndarray:
    img = (img_rgb * 255.0).clip(0,255).astype(np.uint8)
    txt = f"FAKE: {prob_fake*100:.1f}%  REAL: {(1-prob_fake)*100:.1f}%"
    out = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.rectangle(out, (10, 10), (10+370, 40), (0, 0, 0), -1)
    cv2.putText(out, txt, (16, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2, cv2.LINE_AA)
    return out