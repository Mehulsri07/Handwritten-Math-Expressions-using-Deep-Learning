import os
import sys
import numpy as np
from PIL import Image
import kagglehub

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')


def download_dataset(dataset_id: str):
    print(f"⬇️  Downloading {dataset_id} from Kaggle...")
    data_dir = kagglehub.dataset_download(dataset_id)
    return data_dir


def encode_label(text, charset):
    return [charset.index(c) for c in text if c in charset]


def load_kaggle_math_dataset(data_dir, img_height, img_width, charset, max_label_len):
    print("📂  Loading Kaggle math expressions dataset …")

    xlsx_path = None
    img_dir = None
    for root, dirs, files in os.walk(data_dir):
        for f in files:
            if f.endswith('.xlsx'):
                xlsx_path = os.path.join(root, f)
        if 'Handwritten_equations_images' in dirs:
            img_dir = os.path.join(root, 'Handwritten_equations_images')

    if not xlsx_path:
        print("   ⚠️  No Excel file found in Kaggle dataset — skipping real data")
        return None
    if not img_dir:
        img_dir = os.path.dirname(xlsx_path)

    import openpyxl
    wb = openpyxl.load_workbook(xlsx_path)
    ws = wb.active

    entries = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] is not None:
            expr = str(row[0]).strip()
            answer = row[1]
            entries.append((expr, answer))

    print(f"   Found {len(entries)} labeled expressions")

    images = []
    labels = []
    label_lengths = []
    expressions = []
    answers = []
    skipped = 0

    for idx, (expr, answer) in enumerate(entries):
        img_path = os.path.join(img_dir, f"{idx + 1}.png")
        if not os.path.exists(img_path):
            skipped += 1
            continue

        normalized = expr.replace('÷', '/').replace('×', '*')

        encoded = []
        valid = True
        for ch in normalized:
            if ch in charset:
                encoded.append(charset.index(ch))
            else:
                valid = False
                break

        if not valid or len(encoded) == 0 or len(encoded) > max_label_len:
            skipped += 1
            continue

        try:
            img = Image.open(img_path).convert("L")
            img = img.resize((img_width, img_height), Image.LANCZOS)
            arr = np.array(img, dtype=np.float32) / 255.0
            images.append(arr)

            padded = encoded + [-1] * (max_label_len - len(encoded))
            labels.append(padded)
            label_lengths.append(len(encoded))
            expressions.append(normalized)
            answers.append(answer)
        except Exception:
            skipped += 1

    if not images:
        print("   ⚠️  No valid images loaded from Kaggle dataset")
        return None

    images = np.expand_dims(np.array(images, dtype=np.float32), axis=-1)
    labels = np.array(labels, dtype=np.float32)
    label_lengths = np.array(label_lengths, dtype=np.int64)

    print(f"   ✅ Loaded {len(images)} real handwritten images (skipped {skipped})")
    return images, labels, label_lengths, expressions, answers
