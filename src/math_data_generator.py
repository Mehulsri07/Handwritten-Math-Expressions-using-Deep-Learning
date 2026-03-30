
import os
import sys
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')



def _rand_int(lo=1, hi=99):
    return random.randint(lo, hi)


def _rand_float():
    return round(random.uniform(0.1, 99.9), random.choice([1, 2]))


def _rand_num():
    if random.random() < 0.7:
        return str(_rand_int())
    return str(_rand_float())


def _rand_op():
    return random.choice(['+', '-', '*', '/'])


def generate_expression():
    templates = [
        lambda: f"{_rand_num()} {_rand_op()} {_rand_num()}",
        lambda: f"({_rand_num()} {_rand_op()} {_rand_num()})",
        lambda: f"{_rand_num()} {_rand_op()} {_rand_num()} {_rand_op()} {_rand_num()}",
        lambda: f"({_rand_num()} {_rand_op()} {_rand_num()}) {_rand_op()} {_rand_num()}",
        lambda: f"{_rand_num()} {_rand_op()} ({_rand_num()} {_rand_op()} {_rand_num()})",
        lambda: f"({_rand_num()} {_rand_op()} {_rand_num()}) {_rand_op()} ({_rand_num()} {_rand_op()} {_rand_num()})",
        lambda: f"{_rand_int(1, 9)} {_rand_op()} {_rand_int(1, 9)}",
        lambda: f"{_rand_num()}",
    ]

    for _ in range(10):
        template = random.choice(templates)
        expr = template()

        try:
            from src.math_solver import MathSolver, MathSolverError
            solver = MathSolver(expr)
            result = solver.solve()
            if abs(result) > 1e6 or result != result:
                continue
            return expr, result
        except (MathSolverError, Exception):
            continue

    a, b = _rand_int(1, 50), _rand_int(1, 50)
    return f"{a} + {b}", float(a + b)



def _find_fonts():
    fonts = []

    win_fonts = r"C:\Windows\Fonts"
    if os.path.isdir(win_fonts):
        preferred = [
            "inkfree.ttf",
            "segoesc.ttf",
            "segoepr.ttf",
            "comic.ttf",
            "comicbd.ttf",
            "arial.ttf",
            "calibri.ttf",
            "consola.ttf",
            "cour.ttf",
            "times.ttf",
            "verdana.ttf",
        ]
        for fname in preferred:
            fpath = os.path.join(win_fonts, fname)
            if os.path.exists(fpath):
                fonts.append(fpath)

    if not fonts:
        fonts.append(None)

    return fonts


AVAILABLE_FONTS = _find_fonts()


def _get_random_font(size):
    font_path = random.choice(AVAILABLE_FONTS)
    if font_path is None:
        return ImageFont.load_default()
    try:
        return ImageFont.truetype(font_path, size)
    except Exception:
        return ImageFont.load_default()



def render_expression(expression: str, img_width: int, img_height: int) -> np.ndarray:
    scale = 2
    canvas_w, canvas_h = img_width * scale, img_height * scale

    bg = random.randint(220, 255)
    img = Image.new("L", (canvas_w, canvas_h), bg)
    draw = ImageDraw.Draw(img)

    font_size = random.randint(int(canvas_h * 0.35), int(canvas_h * 0.65))
    font = _get_random_font(font_size)

    bbox = draw.textbbox((0, 0), expression, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    if text_w > canvas_w * 0.9:
        font_size = int(font_size * (canvas_w * 0.85) / text_w)
        font = _get_random_font(font_size)
        bbox = draw.textbbox((0, 0), expression, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

    x = (canvas_w - text_w) // 2 + random.randint(-15, 15)
    y = (canvas_h - text_h) // 2 + random.randint(-10, 10)

    ink = random.randint(0, 80)
    draw.text((x, y), expression, fill=ink, font=font)


    if random.random() < 0.5:
        angle = random.uniform(-5, 5)
        img = img.rotate(angle, fillcolor=bg, expand=False)

    if random.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))

    if random.random() < 0.4:
        arr = np.array(img, dtype=np.float32)
        noise = np.random.normal(0, random.uniform(3, 12), arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)

    img = img.resize((img_width, img_height), Image.LANCZOS)

    arr = np.array(img, dtype=np.float32) / 255.0
    return arr



def generate_synthetic_dataset(num_samples, img_height, img_width, charset, max_label_len):
    images = []
    labels = []
    label_lengths = []
    expressions = []
    answers = []

    print(f"🔧  Generating {num_samples} synthetic math expression images …")

    for i in range(num_samples):
        expr, answer = generate_expression()

        encoded = []
        valid = True
        for ch in expr:
            if ch in charset:
                encoded.append(charset.index(ch))
            else:
                valid = False
                break

        if not valid or len(encoded) == 0 or len(encoded) > max_label_len:
            a, b = random.randint(1, 9), random.randint(1, 9)
            expr = f"{a} + {b}"
            answer = float(a + b)
            encoded = [charset.index(ch) for ch in expr]

        arr = render_expression(expr, img_width, img_height)
        images.append(arr)

        padded = encoded + [-1] * (max_label_len - len(encoded))
        labels.append(padded)
        label_lengths.append(len(encoded))
        expressions.append(expr)
        answers.append(answer)

        if (i + 1) % 2000 == 0:
            print(f"   … generated {i + 1}/{num_samples}")

    images = np.expand_dims(np.array(images, dtype=np.float32), axis=-1)
    labels = np.array(labels, dtype=np.float32)
    label_lengths = np.array(label_lengths, dtype=np.int64)

    print(f"   ✅ Generated {len(images)} synthetic images")
    print(f"   Image shape: {images.shape}")
    print(f"   Avg expression length: {np.mean(label_lengths):.1f} chars\n")

    return images, labels, label_lengths, expressions, answers


if __name__ == "__main__":
    from PIL import Image as PILImage
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import CHARSET, IMG_HEIGHT, IMG_WIDTH, MAX_LABEL_LEN

    print("Generating 5 sample expressions:\n")
    for _ in range(5):
        expr, ans = generate_expression()
        arr = render_expression(expr, IMG_WIDTH, IMG_HEIGHT)
        print(f"  {expr:30s} = {ans}")

    imgs, lbls, lens, exprs, anss = generate_synthetic_dataset(
        10, IMG_HEIGHT, IMG_WIDTH, CHARSET, MAX_LABEL_LEN
    )
    os.makedirs("_synth_samples", exist_ok=True)
    for i in range(min(10, len(imgs))):
        img_arr = (imgs[i].squeeze() * 255).astype(np.uint8)
        PILImage.fromarray(img_arr).save(f"_synth_samples/sample_{i}_{exprs[i].replace(' ','')}.png")
    print(f"\nSaved samples to _synth_samples/")
