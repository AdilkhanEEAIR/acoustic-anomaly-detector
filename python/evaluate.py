import argparse
import csv
import json
import time
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score

from common import FEATURES, RESULTS_DIR, TICK_US, Board, load_model, mean_ok, tree_predict

ONBOARD_DIR = RESULTS_DIR / "onboard"
TIMING = {
    "feat_ticks": "feature calculation",
    "inf_ticks": "integer tree",
    "inff_ticks": "float tree",
    "isr_ticks": "sampling interrupt (max)",
}


def record(args):
    board = Board(args.port)
    if not board.classes:
        raise SystemExit("The board has no trained model. Run train.py and upload the firmware again.")
    ONBOARD_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = ONBOARD_DIR / f"{args.label}_{stamp}.csv"

    board.set_fan(args.fan_on, args.speed)
    rows = hits = 0
    t_end = time.time() + args.seconds
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(board.columns + ["pred_name", "label"])
        while time.time() < t_end:
            row = board.read_row()
            if row is None or not mean_ok(row):
                continue
            name = board.class_name(row["pred"])
            writer.writerow([row[c] for c in board.columns] + [name, args.label])
            rows += 1
            hits += name == args.label
            print(f"true={args.label:10s} chip={name:10s} inf={row['inf_ticks'] * TICK_US:.1f} us")
    board.set_fan(False)
    board.close()
    share = hits / rows if rows else 0.0
    print(f"Done: {hits} of {rows} windows correct ({share:.1%}) -> {out_path}")


def summary():
    files = sorted(ONBOARD_DIR.glob("*.csv"))
    if not files:
        raise SystemExit(f"No recordings in {ONBOARD_DIR}. Run evaluate.py with --port and --label first.")
    data = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    acc = accuracy_score(data["label"], data["pred_name"])
    print(f"Windows: {len(data)}, on-board accuracy: {acc:.3f}\n")

    result = {"windows": len(data), "accuracy": round(float(acc), 4), "timing_us": {}}

    model = load_model()
    if model:
        feats = data[FEATURES].values.tolist()
        python_pred = [model["classes"][tree_predict(model, row)] for row in feats]
        same = int(sum(a == b for a, b in zip(python_pred, data["pred_name"])))
        result["chip_equals_python"] = f"{same}/{len(data)}"
        print(f"Chip and Python model give the same class on {same} of {len(data)} windows\n")

    print(f"{'step':28s} {'min':>8s} {'median':>8s} {'max':>8s}  (microseconds)")
    for col, title in TIMING.items():
        us = data[col].values * TICK_US
        stats = {"min": float(np.min(us)), "median": float(np.median(us)), "max": float(np.max(us))}
        result["timing_us"][col] = stats
        print(f"{title:28s} {stats['min']:8.1f} {stats['median']:8.1f} {stats['max']:8.1f}")

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay.from_predictions(
        data["label"], data["pred_name"], ax=ax, cmap="Greens", colorbar=False
    )
    ax.set_title(f"On-board confusion matrix (accuracy {acc:.1%})")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "onboard_confusion.png", dpi=150)
    plt.close(fig)

    (RESULTS_DIR / "onboard.json").write_text(json.dumps(result, indent=2))
    print(f"\nSaved: {RESULTS_DIR / 'onboard_confusion.png'}, {RESULTS_DIR / 'onboard.json'}")


def main():
    parser = argparse.ArgumentParser(description="Check the model that runs on the chip")
    parser.add_argument("--port", help="COM port, for example COM10")
    parser.add_argument("--label", help="true class of the sound you make now")
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--fan-on", action="store_true")
    parser.add_argument("--speed", type=int, choices=range(10))
    parser.add_argument("--summary", action="store_true", help="accuracy and timing from all recordings")
    args = parser.parse_args()

    if args.summary:
        summary()
    elif args.port and args.label:
        record(args)
    else:
        raise SystemExit("Use --port COMx --label NAME to record, or --summary.")


if __name__ == "__main__":
    main()
