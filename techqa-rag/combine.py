import json, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

rows = json.load(open("data/judge_results_gated.json"))
y = np.array([int(r["answerable"]) for r in rows])

sets = {
    "LLM only":          ["conf"],
    "gap only":          ["gap"],
    "gap + top1":        ["gap", "top1"],
    "LLM + gap":         ["conf", "gap"],
    "LLM + gap + gate":  ["conf", "gap", "gated"],
    "all four":          ["conf", "gap", "top1", "gated"],
}
print(f"n={len(y)}, 5-fold CV repeated over 10 seeds\n")
print(f"{'features':20} {'AUC':>13} {'accuracy':>13}")
for name, cols in sets.items():
    X = np.array([[float(r[c]) for c in cols] for r in rows])
    aucs, accs = [], []
    for seed in range(10):
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression()),
                              X, y, cv=cv, method="predict_proba")[:, 1]
        aucs.append(roc_auc_score(y, p)); accs.append(((p >= 0.5) == y).mean())
    print(f"{name:20} {np.mean(aucs):.3f} ± {np.std(aucs):.3f} "
          f"{np.mean(accs):.3f} ± {np.std(accs):.3f}")
