import json, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

rows = json.load(open("data/judge_results_gated.json"))
y = np.array([int(r["answerable"]) for r in rows])
def oof(cols):
    X = np.array([[float(r[c]) for c in cols] for r in rows])
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    return cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression()),
                             X, y, cv=cv, method="predict_proba")[:, 1]

a, b = oof(["gap"]), oof(["conf", "gap", "gated"])
rng, diffs = np.random.default_rng(0), []
for _ in range(2000):
    i = rng.integers(0, len(y), len(y))
    if len(set(y[i])) < 2: continue
    diffs.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
d = np.array(diffs)
print(f"AUC gain (combined − gap): {d.mean():+.3f}")
print(f"95% CI: [{np.percentile(d,2.5):+.3f}, {np.percentile(d,97.5):+.3f}]")
print(f"P(gain > 0): {(d > 0).mean():.2f}")
