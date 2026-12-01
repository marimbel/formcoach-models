"""Fuse a joint-angle classifier with Model A's probabilities (weighted product of the two, per exercise).

    log p_fused = (1 - w) * log p_angles + w * log p_modelA

Why a weighted product and not a classifier stacked on Model A's outputs: Model A scores 98% on its own training
reps (vs 88% on val), so a stacker trained there learns to copy Model A. Here the angle classifier is trained on the
train split, and the single weight w is chosen on val, where Model A's probabilities are honest.

Protocol (no tuning on the test set):
  1. Selection: angle classifier fit on train; w in 0.0..1.0 chosen by macro-F1 over all val reps.
  2. Final: angle classifier refit on train + val; w fixed; evaluated once on the test reps.

Inputs: reps.csv with `features` and `split` (02_make_splits.py), preds_all.csv from 04_eval_model_a.py --export-preds,
and for the test set its reps.csv and pred_test.csv (colab_model_a_test.ipynb).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from formcoach.labels import class_names, errors_for, exercises  # noqa: E402


def table(reps: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    probs = preds[["rep_id", *class_names()]]
    return reps.merge(probs, on="rep_id", how="inner")


def X_of(df: pd.DataFrame, ex: str, kind: str) -> np.ndarray:
    parts = []
    if kind in ("angles", "fusion"):
        f = pd.DataFrame([json.loads(s) for s in df.features]).drop(columns=["view"], errors="ignore")
        parts.append(f.apply(pd.to_numeric, errors="coerce").to_numpy(float))
    if kind in ("model_a", "fusion"):
        cols = [f"{ex}__{e}" for e in errors_for(ex)]
        parts.append(np.log(np.clip(df[cols].to_numpy(float), 1e-4, 1.0)))
    return np.hstack(parts)


def angle_probs(tr: pd.DataFrame, te: pd.DataFrame, ex: str) -> np.ndarray:
    """Probabilities over all of the exercise's classes (columns in errors_for order) from the angle classifier."""
    errs = errors_for(ex)
    ya = tr.error.to_numpy()
    P = np.full((len(te), len(errs)), 1e-4)
    if len(set(ya)) < 2:                          # e.g. lunge: only "correct" in training
        P[:, errs.index(ya[0])] = 1.0
        return P
    clf = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(),
                        LogisticRegression(max_iter=3000, class_weight="balanced"))
    clf.fit(X_of(tr, ex, "angles"), ya)
    pr = clf.predict_proba(X_of(te, ex, "angles"))
    for j, c in enumerate(clf.classes_):
        P[:, errs.index(c)] = pr[:, j]
    return P


def predict(tr: pd.DataFrame, te: pd.DataFrame, w: float) -> pd.DataFrame:
    rows = []
    for ex in exercises():
        a, b = tr[tr.exercise == ex], te[te.exercise == ex]
        if b.empty:
            continue
        errs = errors_for(ex)
        pa = angle_probs(a, b, ex)
        pm = b[[f"{ex}__{e}" for e in errs]].to_numpy(float)
        z = (1 - w) * np.log(np.clip(pa, 1e-4, 1)) + w * np.log(np.clip(pm, 1e-4, 1))
        pred = [errs[i] for i in z.argmax(1)]
        rows.append(pd.DataFrame({"rep_id": b.rep_id.values, "exercise": ex, "true": b.error.values, "pred": pred}))
    return pd.concat(rows, ignore_index=True)


def score(df: pd.DataFrame) -> dict:
    out = {}
    for ex, g in df.groupby("exercise"):
        out[ex] = {"n": int(len(g)), "accuracy": round(accuracy_score(g.true, g.pred), 3),
                   "macro_f1": round(f1_score(g.true, g.pred, average="macro", zero_division=0), 3)}
    yt, yp = df.exercise + "__" + df.true, df.exercise + "__" + df.pred
    out["all"] = {"n": int(len(df)), "accuracy": round(accuracy_score(yt, yp), 3),
                  "macro_f1": round(f1_score(yt, yp, average="macro", zero_division=0), 3),
                  "error_vs_correct_f1": round(f1_score(df.true != "correct", df.pred != "correct", zero_division=0), 3)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=Path, required=True, help="processed/reps.csv (train + val, with split)")
    ap.add_argument("--preds", type=Path, required=True, help="runs/finetune/preds_all.csv")
    ap.add_argument("--test-reps", type=Path, help="test reps.csv")
    ap.add_argument("--test-preds", type=Path, help="runs_test/finetune/pred_test.csv")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    data = table(pd.read_csv(args.reps), pd.read_csv(args.preds))
    train, val = data[data.split == "train"], data[data.split == "val"]
    grid = [round(x, 1) for x in np.arange(0, 1.01, 0.1)]
    sel = {w: score(predict(train, val, w)) for w in grid}
    best = max(grid, key=lambda w: (sel[w]["all"]["macro_f1"], -abs(w - 0.5)))
    res = {"weight_grid_on_val": {str(w): sel[w]["all"] for w in grid}, "chosen_w": best,
           "val": {"angles (w=0)": sel[0.0], "model_a (w=1)": sel[1.0], f"fusion (w={best})": sel[best]}}
    if args.test_reps and args.test_preds:
        test = table(pd.read_csv(args.test_reps), pd.read_csv(args.test_preds))
        trval = pd.concat([train, val])
        res["test"] = {"angles (w=0)": score(predict(trval, test, 0.0)), "model_a (w=1)": score(predict(trval, test, 1.0)),
                       f"fusion (w={best})": score(fused := predict(trval, test, best))}
        fused.to_csv(args.out.with_name("fusion_pred_test.csv"), index=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print("val macro-F1 by w:", {w: v["macro_f1"] for w, v in res["weight_grid_on_val"].items()}, "-> w =", best)
    for stage in [k for k in ("val", "test") if k in res]:
        d = res[stage]
        print(f"\n== {stage} ==")
        for k, v in d.items():
            print(f"{k:16s} " + "  ".join(f"{ex}: acc {m['accuracy']:.2f} F1 {m['macro_f1']:.2f}" for ex, m in v.items()
                                           if ex != "all") + f"  | all acc {v['all']['accuracy']:.2f} "
                  f"err-F1 {v['all']['error_vs_correct_f1']:.2f}")


if __name__ == "__main__":
    main()
