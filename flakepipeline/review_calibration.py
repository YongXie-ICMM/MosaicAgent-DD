"""Optional, offline fitting for the advisory patch controller.

Supply trusted calibration examples, never evaluation fields. scikit-learn
is an extra dependency for fitting, not for the existing workflow.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FieldScore:
    columns: tuple
    trees: object
    linear: object

    def predict(self, rows):
        x = np.asarray([[row[k] for k in self.columns] for row in rows], dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite predictors")
        a = self.trees.predict_proba(x)[:, 1]
        b = self.linear.predict_proba(x)[:, 1]
        return .75 * a + .25 * b

    def __call__(self, features):
        return float(self.predict([features])[0])


def choose_cutoff(scores, targets):
    """Balance false referrals and misses relative to 30% and 45% limits.

    These are development targets among eligible and ineligible patches
    respectively. No guarantee is implied for future fields.
    """
    s, y = np.asarray(scores, dtype=float), np.asarray(targets)
    if (s.ndim != 1 or s.shape != y.shape or not np.isfinite(s).all()
            or set(y) != {0, 1} or s.min() < 0 or s.max() > 1):
        raise ValueError("need finite scores and both outcomes")
    candidates = []
    for i in range(10, 91):
        threshold = i / 100
        false = float((s[y == 1] < threshold).mean())
        missed = float((s[y == 0] >= threshold).mean())
        candidates.append((max(false / .30, missed / .45), false + missed,
                           abs(i - 50), threshold))
    return min(candidates)[-1]


def fit(rows, *, folds=5):
    """Calibrate on one index case per field with optional supporting patches.

    Every row supplies id (field), rank (0 for the index case), features
    (the numeric probe mapping), and accept (0 or 1). Return a callable,
    a threshold and a field-level out-of-fold audit.
    """
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rows = list(rows)
    if not rows or folds < 2:
        raise ValueError("insufficient groups")
    columns = tuple(sorted(rows[0]["features"]))
    groups = [r["id"] for r in rows]
    if (not columns or any(not isinstance(g, str) or not g for g in groups)
            or any(set(r["features"]) != set(columns) or type(r["rank"]) is not int
                   or r["rank"] < 0 for r in rows)
            or len({(r["id"], r["rank"]) for r in rows}) != len(rows)):
        raise ValueError("inconsistent features, groups or within-field ranks")
    y = np.array([r["accept"] for r in rows])
    index = np.array([r["rank"] == 0 for r in rows])
    x = np.array([[r["features"][k] for k in columns] for r in rows], dtype=float)
    if (not np.isfinite(x).all() or set(y) != {0, 1} or len(set(groups)) < folds
            or sum(index) != len(set(groups))):
        raise ValueError("need finite values, two outcomes and one index case per field")

    def train(idx):
        if len(set(y[idx])) != 2:
            raise ValueError("both outcomes required in each training partition")
        trees = ExtraTreesClassifier(n_estimators=256, min_samples_leaf=6, max_features=.45,
                                     n_jobs=1, random_state=17)
        linear = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=1500))
        return FieldScore(columns, trees.fit(x[idx], y[idx]), linear.fit(x[idx], y[idx]))

    audit = []
    for fold, (train_idx, held) in enumerate(GroupKFold(folds).split(x, y, groups)):
        idx = held[index[held]]
        values = train(train_idx).predict([rows[i]["features"] for i in idx])
        audit.extend(dict(id=groups[i], fold=fold, accept=int(y[i]), score=float(score))
                     for i, score in zip(idx, values))
    cutoff = choose_cutoff([r["score"] for r in audit], [r["accept"] for r in audit])
    return train(np.arange(len(rows))), cutoff, audit
