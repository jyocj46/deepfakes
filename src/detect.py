from __future__ import annotations
import os, argparse, sys, csv, glob
import numpy as np
import tensorflow as tf

from utils.image import load_and_preprocess_image
from utils.frames import sample_video_frames
from utils.draw import overlay_probability
from detectors.mesonet import DeepfakeModel

def enable_tf_mem_growth():
    gpus = tf.config.experimental.list_physical_devices('GPU')
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass

def is_image(path: str) -> bool:
    exts = {'.jpg','.jpeg','.png','.bmp','.tiff','.webp'}
    return os.path.splitext(path.lower())[1] in exts

def is_video(path: str) -> bool:
    exts = {'.mp4','.avi','.mov','.mkv','.webm'}
    return os.path.splitext(path.lower())[1] in exts

def iter_images_in_folder(folder: str):
    patterns = ["*.jpg","*.jpeg","*.png","*.bmp","*.tiff","*.webp"]
    paths = []
    for p in patterns:
        paths.extend(glob.glob(os.path.join(folder, p)))
    for p in sorted(paths):
        yield p

def main():
    parser = argparse.ArgumentParser(description="DeepGuardian — Detector de DeepFakes")
    parser.add_argument("--input", required=True, help="Ruta a imagen, video o carpeta con imágenes")
    parser.add_argument("--weights", required=True, help="Ruta a archivo .h5 (modelo completo o pesos)")
    parser.add_argument("--fps", type=int, default=2, help="Frames por segundo a muestrear en video")
    parser.add_argument("--input_size", type=int, default=256, help="Tamaño de entrada (ancho=alto)")
    parser.add_argument("--save_csv", default=None, help="Ruta a CSV para guardar resultados")
    args = parser.parse_args()

    enable_tf_mem_growth()

    model = DeepfakeModel(args.weights, input_size=(args.input_size, args.input_size))

    results = []
    in_path = args.input
    if os.path.isdir(in_path):
        # Carpeta de imágenes
        for img_path in iter_images_in_folder(in_path):
            x = load_and_preprocess_image(img_path, target_size=(args.input_size, args.input_size))
            prob = model.predict_batch(np.expand_dims(x, axis=0))[0].item()
            print(f"[IMG] {os.path.basename(img_path)} => FAKE={prob:.4f} REAL={1-prob:.4f}")
            results.append((img_path, prob))
    else:
        if is_image(in_path):
            x = load_and_preprocess_image(in_path, target_size=(args.input_size, args.input_size))
            prob = model.predict_batch(np.expand_dims(x, axis=0))[0].item()
            print(f"[IMG] {os.path.basename(in_path)} => FAKE={prob:.4f} REAL={1-prob:.4f}")
            results.append((in_path, prob))
        elif is_video(in_path):
            frame_probs = []
            for idx, frame in sample_video_frames(in_path, fps=args.fps, target_size=(args.input_size, args.input_size)):
                prob = model.predict_batch(np.expand_dims(frame, axis=0))[0].item()
                print(f"[VID] frame#{idx:05d} => FAKE={prob:.4f} REAL={1-prob:.4f}")
                frame_probs.append(prob)
            if frame_probs:
                mean_prob = float(np.mean(frame_probs))
                print(f"[VID][RESUMEN] promedio FAKE={mean_prob:.4f} REAL={1-mean_prob:.4f} (frames analizados={len(frame_probs)})")
                results.append((in_path, mean_prob))
            else:
                print("No se pudieron leer frames del video. Verifique el archivo/codec.")
        else:
            print("El argumento --input no es una imagen, video ni carpeta válida.")
            sys.exit(2)

    if args.save_csv:
        out = args.save_csv
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["path","prob_fake","prob_real"])
            for path, p in results:
                w.writerow([path, f"{p:.6f}", f"{1-p:.6f}"])
        print(f"Resultados guardados en: {out}")

if __name__ == "__main__":
    main()