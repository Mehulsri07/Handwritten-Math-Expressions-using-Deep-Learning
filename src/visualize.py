import os
import numpy as np
import matplotlib.pyplot as plt

VIZ_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Vizualizations")
os.makedirs(VIZ_DIR, exist_ok=True)

try:
    plt.style.use("seaborn-darkgrid")
except OSError:
    pass

ACCENT   = "#6C63FF"
ACCENT2  = "#FF6584"
BG       = "#1E1E2E"
CARD     = "#2A2A3C"
TEXT     = "#E0E0E0"
GREEN    = "#2ECC71"
RED      = "#E74C3C"
ORANGE   = "#F39C12"


def _dark_ax(fig, axes):
    fig.patch.set_facecolor(BG)
    for ax in axes:
        ax.set_facecolor(CARD)
        ax.tick_params(colors=TEXT, labelsize=9)
        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.title.set_color(TEXT)
        for s in ax.spines.values():
            s.set_color("#444466")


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


def plot_training(history):
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    _dark_ax(fig, [ax])
    fig.suptitle("Training History — Math OCR (CRNN + CTC)", fontsize=16, fontweight="bold", color="white", y=0.98)

    epochs = range(1, len(history.history["loss"]) + 1)
    ax.plot(epochs, history.history["loss"], label="Train Loss", color=ACCENT, linewidth=2.2, marker="o", markersize=4)
    ax.plot(epochs, history.history["val_loss"], label="Val Loss", color=ACCENT2, linewidth=2.2, marker="s", markersize=4)
    ax.fill_between(epochs, history.history["loss"], alpha=0.08, color=ACCENT)
    ax.fill_between(epochs, history.history["val_loss"], alpha=0.08, color=ACCENT2)
    ax.set_title("CTC Loss per Epoch", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("CTC Loss", fontsize=11)
    ax.legend(fontsize=10, facecolor=CARD, edgecolor="#555577", labelcolor=TEXT)
    ax.grid(alpha=0.15, color="white")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_path = os.path.join(VIZ_DIR, "training_history.png")
    plt.savefig(save_path, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"\n📊  Training plot saved → {save_path}")


def show_sample_predictions(prediction_model, X_test, true_exprs, charset, n=15):
    import matplotlib.gridspec as gridspec

    import sys, os as _os
    sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from src.math_solver import solve_expression

    indices = np.random.choice(len(X_test), size=min(n, len(X_test)), replace=False)
    cols = 5
    rows = (len(indices) + cols - 1) // cols

    fig = plt.figure(figsize=(20, 5 * rows))
    fig.patch.set_facecolor(BG)
    fig.suptitle("Sample Math OCR Predictions  •  Green = Correct  •  Red = Wrong",
                 fontsize=14, fontweight="bold", color="white", y=0.98)

    gs = gridspec.GridSpec(rows, cols, figure=fig, hspace=0.8, wspace=0.3)

    correct = 0
    for i, idx in enumerate(indices):
        row, col = divmod(i, cols)
        ax = fig.add_subplot(gs[row, col])

        img = X_test[idx].squeeze()
        pred_probs = prediction_model.predict(X_test[idx:idx + 1], verbose=0)[0]
        pred_expr = greedy_decode(pred_probs, charset)
        true_expr = true_exprs[idx]
        is_correct = (pred_expr.strip() == true_expr.strip())
        if is_correct:
            correct += 1

        pred_answer = solve_expression(pred_expr)
        true_answer = solve_expression(true_expr)

        ax.imshow(img, cmap="gray", aspect="auto")
        ax.axis("off")

        color = GREEN if is_correct else RED
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(color)
            spine.set_linewidth(2.5)

        ax.set_title(
            f"Pred: {pred_expr} = {pred_answer}\nTrue: {true_expr} = {true_answer}",
            fontsize=9, fontweight="bold", color=color, pad=8, loc="center"
        )

    total_slots = rows * cols
    for j in range(len(indices), total_slots):
        r, c = divmod(j, cols)
        ax = fig.add_subplot(gs[r, c])
        ax.axis("off")

    save_path = os.path.join(VIZ_DIR, "sample_predictions.png")
    plt.savefig(save_path, dpi=150, facecolor=BG, bbox_inches="tight")
    print(f"📊  Sample predictions saved → {save_path}")
    print(f"   ({correct}/{len(indices)} expressions exact-match in sample)")


def compute_metrics(prediction_model, X_test, true_exprs, charset):

    def edit_distance(s1, s2):
        m, n = len(s1), len(s2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m + 1): dp[i][0] = i
        for j in range(n + 1): dp[0][j] = j
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                dp[i][j] = min(
                    dp[i-1][j] + 1,
                    dp[i][j-1] + 1,
                    dp[i-1][j-1] + (0 if s1[i-1] == s2[j-1] else 1)
                )
        return dp[m][n]

    import sys, os as _os
    sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from src.math_solver import solve_expression

    total_cer = 0
    total_chars = 0
    correct_exprs = 0
    correct_answers = 0

    print("\n📏  Computing metrics on test set …")
    preds = prediction_model.predict(X_test, verbose=1)

    for i in range(len(X_test)):
        pred_expr = greedy_decode(preds[i], charset)
        true_expr = true_exprs[i]

        dist = edit_distance(pred_expr, true_expr)
        total_cer += dist
        total_chars += max(len(true_expr), 1)

        if pred_expr.strip() == true_expr.strip():
            correct_exprs += 1

        pred_answer = solve_expression(pred_expr)
        true_answer = solve_expression(true_expr)
        if pred_answer == true_answer and not pred_answer.startswith("Error"):
            correct_answers += 1

    cer = total_cer / total_chars * 100
    expr_acc = correct_exprs / len(X_test) * 100
    answer_acc = correct_answers / len(X_test) * 100

    print(f"\n   ✅ Expression Accuracy : {expr_acc:.2f}%")
    print(f"   ✅ Answer Accuracy     : {answer_acc:.2f}%  (correct result even if OCR imprecise)")
    print(f"   📉 Char Error Rate     : {cer:.2f}%")

    return {"expr_accuracy": expr_acc, "answer_accuracy": answer_acc, "cer": cer}
