"""V5 fixes Backdoor membership to the original tuned SVM, with no new thresholds."""

import json

import joblib
import numpy as np

from SVM.backdoor_svm import OUT as V4, VERSIONS, save_report
from SVM.focus_model import BackdoorSVM
from SVM.unsw_svm import TARGET, evaluate, load_data

OUT = V4.parent / "results_v5"


def main():
    versions = {**VERSIONS, "v4": V4}
    runs = {key: json.loads((p / "summary.json").read_text(encoding="utf-8")) for key, p in versions.items()}
    v3 = joblib.load(versions["v3"] / "focus_svm.joblib")
    model = BackdoorSVM(v3, limits=None)
    _, _, xt, yt, info = load_data()
    if any(run["features"] != list(xt) or run["split"] != info or run["target"] != TARGET
           for run in runs.values()):
        raise ValueError("The compared versions need identical features, split and target")
    reference = joblib.load(versions["v1"] / "linear_svm.joblib")
    if not np.array_equal(reference.predict(xt) == "Backdoor", model.predict(xt) == "Backdoor"):
        raise ValueError("Backdoor decisions changed")
    metrics, pc, cm = evaluate(model, xt, yt)
    summary = dict(target=TARGET, features=list(xt), split=info,
                   model="V1 Backdoor membership with V3 routing for the remaining classes",
                   backdoor_matches_v1=True, test=metrics)
    save_report(OUT, "v5", versions, runs, model, summary, pc, cm)


if __name__ == "__main__":
    main()
