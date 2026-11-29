import argparse
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.tree import DecisionTreeClassifier, plot_tree

from common import (
    DATA_DIR,
    FEATURES,
    MEAN_MAX,
    MEAN_MIN,
    MODEL_HEADERS,
    MODEL_JSON,
    NO_CLASS,
    RESULTS_DIR,
    tree_predict,
)

SKIP_FIRST = 4
TEST_SHARE = 0.25
MAX_SWEEP_DEPTH = 8
FEATURE_MACROS = ["F_RMS", "F_P2P", "F_CREST", "F_ZCR", "F_MAD", "F_DIFF"]


def load_data(binary):
    files = sorted(DATA_DIR.glob("*.csv"))
    if not files:
        raise SystemExit(f"No CSV files in {DATA_DIR}. Record data with logger.py first.")
    train_parts, test_parts = [], []
    total = dropped = 0
    for path in files:
        df = pd.read_csv(path).iloc[SKIP_FIRST:]
        total += len(df)
        good = df[(df["mean"] >= MEAN_MIN) & (df["mean"] <= MEAN_MAX)]
        dropped += len(df) - len(good)
        cut = int(len(good) * (1 - TEST_SHARE))
        train_parts.append(good.iloc[:cut])
        test_parts.append(good.iloc[cut:])
    train = pd.concat(train_parts, ignore_index=True)
    test = pd.concat(test_parts, ignore_index=True)
    if binary:
        for part in (train, test):
            keep = part["label"].isin(["normal", "off"])
            part["label"] = part["label"].where(keep, "anomaly")
    print(f"Files: {len(files)}, windows: {total}, dropped by mean level: {dropped}")
    print(pd.concat([train, test])["label"].value_counts().to_string(), "\n")
    if train["label"].nunique() < 2:
        raise SystemExit("Need at least two classes to train.")
    return train, test, dropped


def fit_tree(train, depth):
    model = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=5, random_state=42)
    model.fit(train[FEATURES].values, train["label"].values)
    return model


def sweep_depth(train, test):
    rows = []
    for depth in range(1, MAX_SWEEP_DEPTH + 1):
        model = fit_tree(train, depth)
        rows.append(
            {
                "depth": depth,
                "train_acc": accuracy_score(train["label"], model.predict(train[FEATURES].values)),
                "test_acc": accuracy_score(test["label"], model.predict(test[FEATURES].values)),
                "leaves": int(model.get_n_leaves()),
            }
        )
    best = max(r["test_acc"] for r in rows)
    chosen = next(r["depth"] for r in rows if r["test_acc"] >= best - 0.01)
    return rows, chosen


def export_tree(model):
    tree = model.tree_
    return {
        "features": FEATURES,
        "classes": [str(c) for c in model.classes_],
        "feature": [int(f) if f >= 0 else -1 for f in tree.feature],
        "threshold": [math.floor(t) if f >= 0 else 0 for f, t in zip(tree.feature, tree.threshold)],
        "threshold_float": [float(t) if f >= 0 else 0.0 for f, t in zip(tree.feature, tree.threshold)],
        "left": [int(i) for i in tree.children_left],
        "right": [int(i) for i in tree.children_right],
        "value": [int(np.argmax(v)) for v in tree.value],
    }


def c_branch(tree, node, indent, as_float):
    pad = "  " * indent
    if tree["feature"][node] < 0:
        return f"{pad}return {tree['value'][node]};\n"
    macro = FEATURE_MACROS[tree["feature"][node]]
    if as_float:
        limit = f"{tree['threshold_float'][node]:.4f}f"
    else:
        limit = str(tree["threshold"][node])
    return (
        f"{pad}if (f[{macro}] <= {limit}) {{\n"
        + c_branch(tree, tree["left"][node], indent + 1, as_float)
        + f"{pad}}} else {{\n"
        + c_branch(tree, tree["right"][node], indent + 1, as_float)
        + f"{pad}}}\n"
    )


def class_id(classes, name):
    return classes.index(name) if name in classes else NO_CLASS


def write_header(tree):
    classes = tree["classes"]
    lines = [
        "#ifndef MODEL_H",
        "#define MODEL_H",
        "",
        "#include <stdint.h>",
        "",
        "#define MODEL_TRAINED 1",
        f"#define MODEL_N_FEATURES {len(FEATURES)}",
        f"#define MODEL_N_CLASSES {len(classes)}",
        f"#define MODEL_CLASS_NORMAL {class_id(classes, 'normal')}",
        f"#define MODEL_CLASS_OFF {class_id(classes, 'off')}",
        f'#define MODEL_CLASSES "{",".join(classes)}"',
        "",
    ]
    lines += [f"#define {macro} {i}" for i, macro in enumerate(FEATURE_MACROS)]
    text = "\n".join(lines) + "\n\n"
    text += "static inline uint8_t model_predict(const uint16_t *f) {\n"
    text += c_branch(tree, 0, 1, as_float=False)
    text += "}\n\n"
    text += "static inline uint8_t model_predict_float(const float *f) {\n"
    text += c_branch(tree, 0, 1, as_float=True)
    text += "}\n\n#endif\n"
    for path in MODEL_HEADERS:
        if path.parent.exists():
            path.write_text(text)
            print(f"Model for the chip: {path}")


def save_plots(model, tree, train, test, y_pred, acc, sweep, chosen):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay.from_predictions(test["label"], y_pred, ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Test confusion matrix (accuracy {acc:.1%})")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 7))
    plot_tree(
        model,
        feature_names=FEATURES,
        class_names=tree["classes"],
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax,
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "decision_tree.png", dpi=150)
    plt.close(fig)

    data = pd.concat([train, test])
    labels = sorted(data["label"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, feat in zip(axes.flat, FEATURES):
        ax.boxplot([data.loc[data["label"] == lb, feat] for lb in labels])
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, rotation=30)
        ax.set_title(feat)
    fig.suptitle("Time-domain features by class")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "features_by_class.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    depths = [r["depth"] for r in sweep]
    ax.plot(depths, [r["train_acc"] for r in sweep], marker="o", label="train")
    ax.plot(depths, [r["test_acc"] for r in sweep], marker="o", label="test")
    ax.axvline(chosen, color="gray", linestyle="--", label=f"chosen depth {chosen}")
    ax.set_xlabel("tree depth")
    ax.set_ylabel("accuracy")
    ax.set_title("Accuracy vs tree depth")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "depth_sweep.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train the decision tree and export it for the chip")
    parser.add_argument("--binary", action="store_true", help="normal vs anomaly (off stays off)")
    parser.add_argument("--max-depth", type=int, help="fixed tree depth, default: chosen by the sweep")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train, test, dropped = load_data(args.binary)

    sweep, chosen = sweep_depth(train, test)
    if args.max_depth:
        chosen = args.max_depth
    print("depth  train   test   leaves")
    for r in sweep:
        mark = "  <- chosen" if r["depth"] == chosen else ""
        print(f"{r['depth']:5d}  {r['train_acc']:.3f}  {r['test_acc']:.3f}  {r['leaves']:6d}{mark}")

    model = fit_tree(train, chosen)
    tree = export_tree(model)

    x_test = test[FEATURES].values
    y_float = model.predict(x_test)
    y_int = [tree["classes"][tree_predict(tree, row)] for row in x_test.tolist()]
    acc_float = accuracy_score(test["label"], y_float)
    acc_int = accuracy_score(test["label"], y_int)
    same = int(sum(a == b for a, b in zip(y_float, y_int)))
    report = classification_report(test["label"], y_int, digits=3, zero_division=0)

    print(f"\nFloat thresholds accuracy:   {acc_float:.3f}")
    print(f"Integer thresholds accuracy: {acc_int:.3f}")
    print(f"Same answer on {same} of {len(y_int)} test windows\n")
    print(report)
    importances = sorted(zip(FEATURES, model.feature_importances_), key=lambda t: -t[1])
    print("Feature importance:")
    for name, imp in importances:
        print(f"  {name:12s} {imp:.3f}")

    n_nodes = sum(1 for f in tree["feature"] if f >= 0)
    metrics = {
        "accuracy_float": round(float(acc_float), 4),
        "accuracy_int": round(float(acc_int), 4),
        "same_answers": same,
        "n_train": len(train),
        "n_test": len(test),
        "dropped_by_mean": int(dropped),
        "classes": tree["classes"],
        "depth": int(model.get_depth()),
        "leaves": int(model.get_n_leaves()),
        "decision_nodes": n_nodes,
        "threshold_bytes_int16": 2 * n_nodes,
        "threshold_bytes_float": 4 * n_nodes,
        "feature_importance": {k: round(float(v), 4) for k, v in importances},
        "depth_sweep": [{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in sweep],
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (RESULTS_DIR / "report.txt").write_text(
        f"Float thresholds accuracy:   {acc_float:.3f}\n"
        f"Integer thresholds accuracy: {acc_int:.3f}\n"
        f"Same answer on {same} of {len(y_int)} test windows\n\n{report}"
    )
    MODEL_JSON.write_text(json.dumps(tree, indent=2))
    write_header(tree)
    save_plots(model, tree, train, test, y_int, acc_int, sweep, chosen)
    print(f"\nResults saved in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
