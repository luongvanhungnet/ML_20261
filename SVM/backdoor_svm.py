"""Conservative Backdoor calibration using V1 and V2 training margins."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from SVM.focus_model import BackdoorSVM, backdoor_rule
from SVM.focus_svm import FOLDERS, OUT as V3, validation_margins
from SVM.svm_v2 import per_label
from SVM.unsw_svm import SEED, TARGET, evaluate, load_data

OUT = V3.parent / "results_v4"
VERSIONS = {**FOLDERS, "v3": V3}


def limits(v1, raw, truth, j):
    previous = v1.argmax(axis=1) == j
    positive = truth == j
    gap = raw[:, j] - np.delete(raw, j, axis=1).max(axis=1)
    # Veto only if no true V1 Backdoor prediction would be lost on calibration rows.
    veto = max((v for v in np.arange(-15, -4) / 10
                if not (previous & positive & (gap < v)).any()), default=-2.0)
    # Require validation support and at least one correct extra alert in three.
    add = 1.0
    for threshold in np.arange(-18, 1) / 20:
        extra = ~previous & (raw[:, j] >= threshold)
        if extra.sum() >= 10 and positive[extra].mean() >= 1 / 3:
            add = threshold
            break
    return float(veto), float(add)


def run(x, y, xt, yt, info, runs, margins):
    v1, raw, valid = margins
    v3 = joblib.load(V3 / "focus_svm.joblib")
    classes = pd.Index(v3.classes_)
    j = classes.get_loc("Backdoor")
    truth = classes.get_indexer(y.iloc[valid])
    groups = pd.util.hash_pandas_object(x.iloc[valid], index=False).to_numpy()
    pred = np.empty_like(truth)
    for fit, check in GroupKFold(4, shuffle=True, random_state=SEED).split(truth, groups=groups):
        pair = limits(v1[fit], raw[fit], truth[fit], j)
        pred[check] = backdoor_rule(v1[check], raw[check], classes, v3.shifts, v3.gates, pair)
    f1 = per_label(truth, pred, len(classes))
    pair = limits(v1, raw, truth, j)
    model = BackdoorSVM(v3, pair)
    if any(run["features"] != list(model.feature_names_in_) or run["split"] != info
           or run["target"] != TARGET for run in runs.values()):
        raise ValueError("Incompatible model or evaluation split")
    print("Gate limits and grouped validation F1:", pair, f1.mean(), f1, flush=True)
    metrics, pc, cm = evaluate(model, xt, yt)
    summary = dict(target=TARGET, features=list(x), split=info, model="V3 with Backdoor guard",
                   veto_gap=pair[0], add_margin=pair[1],
                   validation=dict(macro_f1=f1.mean(), per_class_f1=dict(zip(classes, f1))), test=metrics)
    save_report(OUT, "v4", VERSIONS, runs, model, summary, pc, cm)


def save_report(folder, version, versions, runs, model, summary, pc, cm):
    scores = pd.DataFrame({key: run["test"] for key, run in runs.items()})
    by_class = pd.DataFrame({key: pd.read_csv(path / "per_class.csv", index_col=TARGET)["f1-score"]
                             for key, path in versions.items()})
    scores[version] = pd.Series(summary["test"])
    by_class[version] = pc["f1-score"]
    folder.mkdir(exist_ok=True)
    for frame, name in [(scores, "comparison"), (by_class, "f1_by_class")]:
        frame[f"delta_{version}_v1"] = frame[version] - frame["v1"]
        frame.to_csv(folder / f"{name}.csv", index_label=frame.index.name or "metric")
        print(frame.to_string())
    pc.to_csv(folder / "per_class.csv")
    cm.to_csv(folder / "confusion_matrix.csv")
    joblib.dump(model, folder / "backdoor_svm.joblib", compress=3)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    runs = {k: json.loads((p / "summary.json").read_text(encoding="utf-8")) for k, p in VERSIONS.items()}
    x, y, xt, yt, info = load_data()
    run(x, y, xt, yt, info, runs, validation_margins(x, y, runs))


if __name__ == "__main__":
    main()
