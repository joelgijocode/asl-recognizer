"""Train, compare models, run the ablation study, and save the best model.

Usage:
    python src/train.py

Data (either or both):
    data/public_landmarks.csv  -- from import_dataset.py (Kaggle ASL Alphabet)
    data/landmarks.csv         -- your webcam recordings (collect_data.py)

Test sets (always hold out whole sessions, never random frames):
    public test                  held-out chunks of the public data
    you (unseen signer)          ALL your data, model trained on public only
    you (leave-one-round-out)    train on public + all but one of your rounds,
                                 test on the left-out round; averaged over rounds.
                                 Needs 2+ rounds. This is the most realistic score.

Part 1 compares model types. Part 2 (ablation) takes the best model type and
tests each improvement idea from features.py one at a time, then the
combination of the ones that helped. The overall best is retrained on ALL
data and saved, together with its feature config, for app.py.
"""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import augment, build_features, to_points
from landmarks import FEATURE_NAMES

ROOT = Path(__file__).resolve().parent.parent
OWN_PATH = ROOT / "data" / "landmarks.csv"
PUBLIC_PATH = ROOT / "data" / "public_landmarks.csv"
MODEL_PATH = ROOT / "models" / "best_model.joblib"
REPORTS = ROOT / "reports"

MODELS = {
    "knn (baseline)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
    "random forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    "mlp": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64),
                                                         early_stopping=True,
                                                         max_iter=500, random_state=42)),
}

ABLATIONS = {
    "baseline": {},
    "+ mirror": {"mirror": True},
    "+ small rotation": {"rotate": True},
    "- depth (z)": {"drop_z": True},
    "+ hand-shape features": {"shape": True},
}

PUBLIC, UNSEEN, LORO = "public test", "you (unseen signer)", "you (leave-one-round-out)"


# ---------- data ----------

def load(path):
    return pd.read_csv(path) if path.exists() else None


def add_rounds(own):
    """Number each letter's sessions 0, 1, 2... in recording order (= rounds)."""
    order = own.drop_duplicates("session")[["session", "label"]].copy()
    order["round"] = order.groupby("label").cumcount()
    return own.merge(order[["session", "round"]], on="session", how="left")


def session_split(df):
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(splitter.split(df, df["label"], groups=df["session"]))
    return df.iloc[train_idx], df.iloc[test_idx]


# ---------- training / scoring ----------

def fit(template, cfg, train_df):
    rng = np.random.default_rng(0)
    pts, y = augment(to_points(train_df[FEATURE_NAMES]), train_df["label"].to_numpy(), cfg, rng)
    return clone(template).fit(build_features(pts, cfg), y)


def predict(model, cfg, df):
    return model.predict(build_features(to_points(df[FEATURE_NAMES]), cfg))


def metrics(y_true, y_pred):
    return {"accuracy": round(accuracy_score(y_true, y_pred), 4),
            "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4)}


def evaluate(template, cfg, data):
    """Score one (model, config) on every available test set.
    Returns (scores, (y_true, y_pred) for the most realistic test)."""
    scores, realistic = {}, None
    pub_train, pub_test, own, n_rounds = data["pub_train"], data["pub_test"], data["own"], data["rounds"]

    if pub_train is not None:
        model = fit(template, cfg, pub_train)
        scores[PUBLIC] = metrics(pub_test["label"], predict(model, cfg, pub_test))
        if own is not None:
            pred = predict(model, cfg, own)
            scores[UNSEEN] = metrics(own["label"], pred)
            realistic = (own["label"].to_numpy(), pred)

    if n_rounds >= 2:
        y_true, y_pred = [], []
        for r in range(n_rounds):
            test = own[own["round"] == r]
            train = own[own["round"] != r]
            if pub_train is not None:
                train = pd.concat([pub_train, train])
            model = fit(template, cfg, train)
            y_true.append(test["label"].to_numpy())
            y_pred.append(predict(model, cfg, test))
        y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)
        scores[LORO] = metrics(y_true, y_pred)
        realistic = (y_true, y_pred)

    return scores, realistic


def headline(scores):
    """The most realistic test available."""
    for key in (LORO, UNSEEN, PUBLIC):
        if key in scores:
            return key, scores[key]["macro_f1"]


def to_rows(part, name, scores):
    return [{"part": part, "name": name, "test set": t, **s} for t, s in scores.items()]


# ---------- main ----------

def main():
    own, public = load(OWN_PATH), load(PUBLIC_PATH)
    if own is None and public is None:
        raise SystemExit("No data yet. Run collect_data.py and/or import_dataset.py first.")

    data = {"pub_train": None, "pub_test": None, "own": None, "rounds": 0}
    if public is not None:
        data["pub_train"], data["pub_test"] = session_split(public)
        print(f"public data: {len(public)} samples, {public['session'].nunique()} sessions")
    if own is not None:
        own = add_rounds(own)
        data["own"] = own
        data["rounds"] = int(own["round"].max()) + 1
        print(f"your data: {len(own)} samples, {data['rounds']} round(s) per letter (max)")
    if public is None and data["rounds"] < 2:
        raise SystemExit("Record at least 2 rounds of every letter, or import a public dataset.")

    rows = []

    # Part 1: model comparison (baseline features)
    print("\nPart 1: comparing models (this takes a minute or two)...")
    part1 = {}
    for name, template in MODELS.items():
        scores, _ = evaluate(template, {}, data)
        part1[name] = scores
        rows += to_rows("models", name, scores)
    key, _ = headline(next(iter(part1.values())))
    best_model = max(part1, key=lambda m: headline(part1[m])[1])
    print(f"Best model type on '{key}': {best_model}")

    # Part 2: ablation with the best model type
    print(f"\nPart 2: ablation study with {best_model}...")
    template = MODELS[best_model]
    part2, preds = {}, {}
    for name, cfg in ABLATIONS.items():
        scores, realistic = (part1[best_model], None) if name == "baseline" else evaluate(template, cfg, data)
        part2[name] = (cfg, scores)
        preds[name] = realistic
    base = headline(part2["baseline"][1])[1]
    helped = [n for n, (cfg, s) in part2.items() if n != "baseline" and headline(s)[1] > base]
    if len(helped) >= 2:
        combo = {k: v for n in helped for k, v in part2[n][0].items()}
        name = "combined: " + ", ".join(n.lstrip("+- ") for n in helped)
        scores, realistic = evaluate(template, combo, data)
        part2[name] = (combo, scores)
        preds[name] = realistic
    for name, (cfg, scores) in part2.items():
        rows += to_rows("ablation", name, scores)

    # Print tables
    table = pd.DataFrame(rows)
    for part in ("models", "ablation"):
        wide = table[table["part"] == part].pivot(index="name", columns="test set", values="macro_f1")
        wide = wide.reindex([n for n in (MODELS if part == "models" else part2) if n in wide.index])
        wide = wide[[c for c in (PUBLIC, UNSEEN, LORO) if c in wide.columns]]
        title = "Part 1: models" if part == "models" else f"Part 2: ablation ({best_model})"
        print(f"\n{title} -- macro-F1\n{wide.to_string()}")

    # Choose the best config overall
    best_cfg_name = max(part2, key=lambda n: headline(part2[n][1])[1])
    best_cfg = part2[best_cfg_name][0]
    print(f"\nBest overall: {best_model} with '{best_cfg_name}' "
          f"(macro-F1 {headline(part2[best_cfg_name][1])[1]:.3f} on '{key}')")

    REPORTS.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    table.to_csv(REPORTS / "results.csv", index=False)
    (REPORTS / "results.json").write_text(json.dumps({
        "headline_test": key, "best_model": best_model, "best_config_name": best_cfg_name,
        "best_config": best_cfg, "models": part1,
        "ablation": {n: s for n, (_, s) in part2.items()}}, indent=2))

    # Confusion matrix for the best setup on the most realistic test
    y_true, y_pred = preds.get(best_cfg_name) or evaluate(template, best_cfg, data)[1] or (None, None)
    if y_true is not None:
        fig, ax = plt.subplots(figsize=(10, 10))
        ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, colorbar=False, cmap="Blues",
                                                normalize="true", values_format=".2f")
        ax.set_title(f"{best_model}, {best_cfg_name}: {key}")
        fig.tight_layout()
        fig.savefig(REPORTS / "confusion_matrix.png", dpi=120)

    # Final model on ALL data, saved with its config for app.py
    everything = pd.concat([d[FEATURE_NAMES + ["label"]] for d in (public, own) if d is not None])
    final = fit(template, best_cfg, everything)
    joblib.dump({"model": final, "config": best_cfg, "model_name": best_model,
                 "config_name": best_cfg_name}, MODEL_PATH)
    print(f"Saved final model (trained on all {len(everything)} samples) to {MODEL_PATH}")
    print(f"Reports: {REPORTS}/results.csv, results.json, confusion_matrix.png")


if __name__ == "__main__":
    main()
