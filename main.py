import os
import sys
import warnings

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
from sklearn.model_selection import train_test_split

from config import (
    IMG_HEIGHT, IMG_WIDTH, EPOCHS, BATCH_SIZE,
    RANDOM_SEED, KAGGLE_DATASET_ID, CHARSET, MAX_LABEL_LEN,
    SYNTHETIC_SAMPLES
)
from src.callbacks import get_callbacks
from src.data_loader import download_dataset, load_kaggle_math_dataset
from src.math_data_generator import generate_synthetic_dataset
from src.model import build_model
from src.trainer import train_model
from src.visualize import plot_training, show_sample_predictions, compute_metrics

warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


def main():
    print("=" * 65)
    print("   MATH OCR — CRNN + CTC | Recognize & Solve Expressions")
    print("=" * 65 + "\n")

    data_dir = download_dataset(KAGGLE_DATASET_ID)
    kaggle_result = load_kaggle_math_dataset(
        data_dir, IMG_HEIGHT, IMG_WIDTH, CHARSET, MAX_LABEL_LEN
    )

    synth_images, synth_labels, synth_lengths, synth_exprs, synth_answers = \
        generate_synthetic_dataset(
            SYNTHETIC_SAMPLES, IMG_HEIGHT, IMG_WIDTH, CHARSET, MAX_LABEL_LEN
        )

    if kaggle_result is not None:
        real_imgs, real_lbls, real_lens, real_exprs, real_answers = kaggle_result
        repeat_factor = max(1, SYNTHETIC_SAMPLES // (len(real_imgs) * 5))
        print(f"   Repeating {len(real_imgs)} real images ×{repeat_factor} for balance")

        images = np.concatenate([np.tile(real_imgs, (repeat_factor, 1, 1, 1)), synth_images])
        labels = np.concatenate([np.tile(real_lbls, (repeat_factor, 1)), synth_labels])
        label_lengths = np.concatenate([np.tile(real_lens, repeat_factor), synth_lengths])
        expressions = real_exprs * repeat_factor + synth_exprs
    else:
        images = synth_images
        labels = synth_labels
        label_lengths = synth_lengths
        expressions = synth_exprs

    print(f"\n   📊 Total dataset: {len(images)} images "
          f"({len(images) - len(synth_images)} real + {len(synth_images)} synthetic)\n")

    indices = np.arange(len(images))
    idx_train, idx_temp = train_test_split(
        indices, test_size=0.30, random_state=RANDOM_SEED
    )
    idx_val, idx_test = train_test_split(
        idx_temp, test_size=0.50, random_state=RANDOM_SEED
    )

    num_timesteps = IMG_WIDTH // 4

    def make_data(idxs):
        return {
            "images": images[idxs],
            "labels": labels[idxs],
            "input_lengths": np.full((len(idxs), 1), num_timesteps, dtype=np.int64),
            "label_lengths": label_lengths[idxs].reshape(-1, 1),
        }

    train_data = make_data(idx_train)
    val_data = make_data(idx_val)
    test_data = make_data(idx_test)
    test_exprs = [expressions[i] for i in idx_test]

    print(f"Split  →  train: {len(idx_train)}  |  val: {len(idx_val)}  |  test: {len(idx_test)}\n")

    num_chars = len(CHARSET)
    training_model, prediction_model = build_model(IMG_HEIGHT, IMG_WIDTH, num_chars)
    prediction_model.summary()

    callbacks = get_callbacks()
    training_model, history = train_model(
        training_model, train_data, val_data,
        epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=callbacks
    )

    if os.path.exists("best_math_ocr_model.weights.h5"):
        training_model.load_weights("best_math_ocr_model.weights.h5")
        print("   Loaded best checkpoint weights")

    metrics = compute_metrics(prediction_model, test_data["images"], test_exprs, CHARSET)

    plot_training(history)
    show_sample_predictions(prediction_model, test_data["images"], test_exprs, CHARSET)

    prediction_model.save("math_ocr_prediction_model.h5")
    print("\n💾  Prediction model saved → math_ocr_prediction_model.h5")

    print("\n" + "=" * 65)
    print("   Math OCR Training complete!")
    print("   Try: python predict_my_photo.py")
    print("=" * 65)


if __name__ == "__main__":
    main()
