# Handwritten Math Expressions using Deep Learning

Take a photo of a handwritten arithmetic expression like `(12+7)*3`, and this model reads it and solves it.

It is an OCR model built as a **CRNN** (convolutional layers + bidirectional LSTMs) trained with **CTC loss**, so it reads the whole expression left to right without having to segment individual characters first. The recognised text is then evaluated by a small hand-written recursive-descent parser, not Python's `eval`.

![Sample predictions](Vizualizations/sample_predictions.png)

## How it works

1. **Data:** the [Handwritten Math Expressions dataset](https://www.kaggle.com/datasets/govindaramsriram/handwritten-math-expressions-dataset) from Kaggle (downloaded automatically with `kagglehub`), mixed with 3,000 synthetically rendered expressions to cover more digit and operator combinations.
2. **Model** (`src/model.py`): 4 Conv2D blocks turn a 64x256 grayscale image into a sequence of feature columns, which 2 bidirectional LSTM layers (128 and 64 units) read before a softmax over the character set `0-9 + - * / ( ) . =`.
3. **Training** (`src/trainer.py`): CTC loss, with early stopping, learning-rate reduction on plateau and best-checkpoint saving.
4. **Decoding and solving:** greedy CTC decoding turns the output into a string, and `src/math_solver.py` parses it with correct operator precedence and brackets.
5. **Evaluation:** character error rate (CER) on a held-out test split, plus the training curves and sample predictions in `Vizualizations/`.

![Training history](Vizualizations/training_history.png)

## Running it

```bash
git clone https://github.com/Mehulsri07/Handwritten-Math-Expressions-using-Deep-Learning.git
cd Handwritten-Math-Expressions-using-Deep-Learning
pip install -r requirements.txt
```

**Train** (downloads the dataset, trains, evaluates, and saves `math_ocr_prediction_model.h5`):

```bash
python main.py
```

Downloading from Kaggle needs a Kaggle account; see the [kagglehub docs](https://github.com/Kaggle/kagglehub#authenticate) for authentication.

**Try your own handwriting:** put photos of expressions in `test_images/` and run:

```bash
python predict_my_photo.py
```

It prints a table of each image, the expression the model read, the answer, and the model's confidence.

## Project structure

```text
├── main.py               # Full pipeline: data, training, evaluation, plots
├── predict_my_photo.py   # Recognise and solve your own photos
├── config.py             # Image size, character set, epochs, dataset id
└── src/
    ├── data_loader.py         # Kaggle download and preprocessing
    ├── math_data_generator.py # Synthetic expressions rendered from fonts
    ├── model.py               # CRNN + CTC model
    ├── trainer.py, callbacks.py
    ├── math_solver.py         # Safe expression parser and evaluator
    └── visualize.py           # Training curves, sample predictions, CER
```

## Tech stack

Python, TensorFlow/Keras, NumPy, scikit-learn, Pillow, Matplotlib, kagglehub.
