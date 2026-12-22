"""Spearman and top-5 overlap between two rankings, for two forests."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

SEED = 29


def overlap(a, b, k=5):
    return len(set(np.argsort(-a)[:k]) & set(np.argsort(-b)[:k])) / k


def run():
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=SEED, stratify=y)
    rows = []
    for name, cls in [("random forest", RandomForestClassifier), ("extra trees", ExtraTreesClassifier)]:
        model = cls(200, random_state=SEED).fit(Xtr, ytr)
        perm = permutation_importance(model, Xte, yte, n_repeats=10, random_state=SEED,
                                      scoring="neg_brier_score").importances_mean
        imp = model.feature_importances_
        rows.append({"model": name, "spearman": spearmanr(imp, perm).statistic,
                     "top5_overlap": overlap(imp, perm), "accuracy": model.score(Xte, yte)})
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6, 4))
    table.set_index("model")[["spearman", "top5_overlap"]].plot.bar(ax=ax, rot=0)
    ax.set_ylim(0, 1)
    return table, fig


if __name__ == "__main__":
    from report import save

    save(*run())
