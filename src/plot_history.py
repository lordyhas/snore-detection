"""
Snore Detection - plot the learning curves saved by a training.

    python -m src.plot_history models/mobile_tiny_history.json
    python -m src.plot_history models/modal/*/history.json --output comparison.png

Author: Hassan Kajila
"""

import argparse
import json
import os
import sys


def load_history(path: str) -> dict:
    with open(path, encoding="utf-8") as file:
        history = json.load(file)
    if not history.get("epochs"):
        raise ValueError(f"{path} contains no epoch.")
    return history


def _label(path: str, history: dict, several: bool) -> str:
    """The model name, plus the run folder when several runs are compared."""
    if not several:
        return history["model_name"]
    folder = os.path.basename(os.path.dirname(os.path.abspath(path)))
    return f"{history['model_name']} ({folder})"


def plot_histories(paths: list[str], output: str | None = None, show: bool = False) -> str | None:
    """Draw loss, validation accuracy and F1, and learning rate for one or more runs."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")  # no window needed to write a file
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    histories = [load_history(path) for path in paths]
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    loss_axis, accuracy_axis, f1_axis, rate_axis = axes.flat

    for path, history in zip(paths, histories):
        label = _label(path, history, len(paths) > 1)
        epochs = [entry["epoch"] for entry in history["epochs"]]
        line, = loss_axis.plot(
            epochs, [entry["validation_loss"] for entry in history["epochs"]],
            label=f"{label} validation",
        )
        loss_axis.plot(
            epochs, [entry["train_loss"] for entry in history["epochs"]],
            linestyle="--", color=line.get_color(), label=f"{label} train",
        )
        # the best epoch is the one whose weights were kept
        loss_axis.axvline(history["best_epoch"], color=line.get_color(), linestyle=":")
        accuracy_axis.plot(
            epochs,
            [entry["validation_metrics"]["accuracy"] for entry in history["epochs"]],
            color=line.get_color(), label=label,
        )
        f1_axis.plot(
            epochs,
            [entry["validation_metrics"]["f1"] for entry in history["epochs"]],
            color=line.get_color(), label=label,
        )
        rate_axis.plot(
            epochs, [entry["learning_rate"] for entry in history["epochs"]],
            color=line.get_color(), label=label,
        )

    loss_axis.set_title("Loss (dotted line: best epoch)")
    loss_axis.set_ylabel("binary cross-entropy")
    accuracy_axis.set_title("Validation accuracy")
    f1_axis.set_title("Validation F1")
    rate_axis.set_title("Learning rate")
    rate_axis.set_yscale("log")
    for axis in axes.flat:
        axis.grid(alpha=0.3)
        axis.legend(fontsize="small")
    for axis in axes[1]:
        axis.set_xlabel("epoch")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    figure.tight_layout()

    if output is None and not show:
        output = os.path.splitext(paths[0])[0] + ".png"
    if output is not None:
        figure.savefig(output, dpi=120)
    if show:
        plt.show()
    plt.close(figure)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot training histories.")
    parser.add_argument("histories", nargs="+", help="history JSON files written by training")
    parser.add_argument("--output", help="image file (default: next to the first history)")
    parser.add_argument("--show", action="store_true", help="open a window instead of a file")
    args = parser.parse_args(argv)

    for path in args.histories:
        history = load_history(path)
        best = history["epochs"][history["best_epoch"] - 1]
        print(
            f"{path}: {history['model_name']}, {len(history['epochs'])} epochs on "
            f"{history.get('device', '?')}, best epoch {history['best_epoch']} "
            f"(validation loss {best['validation_loss']:.4f}, "
            f"accuracy {best['validation_metrics']['accuracy']:.4f}, "
            f"F1 {best['validation_metrics']['f1']:.4f})"
        )
    output = plot_histories(args.histories, args.output, args.show)
    if output:
        print(f"Saved the curves to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
