import os
import sys
import numpy as np
import tensorflow as tf

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
from PIL import Image

IMG_HEIGHT = 64
IMG_WIDTH  = 256
CHARSET    = "0123456789+-*/().= "

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PHOTO_DIR   = os.path.join(SCRIPT_DIR, "test_images")
MODEL_PATH  = os.path.join(SCRIPT_DIR, "math_ocr_prediction_model.h5")
os.makedirs(PHOTO_DIR, exist_ok=True)

SUPPORTED_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp")


def greedy_decode(prediction, charset):
    blank = len(charset)
    argmax = np.argmax(prediction, axis=1)
    decoded = []
    prev = -1
    for idx in argmax:
        if idx != prev:
            if idx != blank:
                decoded.append(charset[idx])
        prev = idx
    return ''.join(decoded)


def predict_image(image_path, model):
    img = Image.open(image_path).convert("L")
    img = img.resize((IMG_WIDTH, IMG_HEIGHT), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=(0, -1))

    pred = model.predict(arr, verbose=0)[0]
    expression = greedy_decode(pred, CHARSET)
    confidence = float(np.mean(np.max(pred, axis=1)))
    return expression, confidence


def main():
    import sys
    sys.path.insert(0, SCRIPT_DIR)
    from src.math_solver import solve_expression

    print("=" * 65)
    print("  🧮  Math OCR — Recognize & Solve Handwritten Expressions")
    print("=" * 65)
    print(f"\n📁  Photo folder : {PHOTO_DIR}")

    if not os.path.exists(MODEL_PATH):
        print(f"\n❌ Model not found at: {MODEL_PATH}")
        print("   Train the model first: python main.py")
        return

    image_files = sorted([
        f for f in os.listdir(PHOTO_DIR)
        if f.lower().endswith(SUPPORTED_EXT)
    ])

    if not image_files:
        print(f"\n⚠️  No images found! Place your math expression photos in:\n   {PHOTO_DIR}")
        print(f"   Supported formats: {', '.join(SUPPORTED_EXT)}")
        return

    print(f"   Found {len(image_files)} image(s)\n")

    print("Loading Math OCR model …")
    model = tf.keras.models.load_model(MODEL_PATH)
    print()

    print("-" * 65)
    print(f"  {'IMAGE':<25s}  {'EXPRESSION':<20s}  {'ANSWER':<12s}  {'CONF':>6s}")
    print("-" * 65)

    for filename in image_files:
        filepath = os.path.join(PHOTO_DIR, filename)
        expression, confidence = predict_image(filepath, model)

        answer = solve_expression(expression)

        print(f"  📷 {filename:<25s}  {expression:<20s}  = {answer:<10s}  ({confidence:.0%})")

    print("-" * 65)
    print(f"\n✅  Done! Predicted & solved {len(image_files)} expression(s).")


if __name__ == "__main__":
    main()
