"""Compare four classifiers on a fixed split, with and without PCA."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

NUMERIC = ["age", "avg_glucose_level", "hypertension", "heart_disease", "bmi"]
FEATURES = NUMERIC + ["smoking_status"]


def demo():
    """Generate fictional inputs and an arbitrary, noisy minority label."""
    rng = np.random.default_rng(42)
    n = 1000
    x = pd.DataFrame({
        "age": rng.integers(18, 86, n),
        "avg_glucose_level": rng.uniform(65, 210, n),
        "hypertension": rng.binomial(1, 0.2, n),
        "heart_disease": rng.binomial(1, 0.1, n),
        "bmi": rng.uniform(18, 42, n),
        "smoking_status": rng.choice(["formerly smoked", "smokes", "never smoked", "Unknown"], n),
    })
    x.loc[::15, "bmi"] = np.nan
    score = rng.normal(size=n) + 0.6 * x.hypertension + x.age / 45
    x["stroke"] = (score > np.quantile(score, 0.94)).astype(int)
    return x


def pipeline(model, pca):
    preprocess = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC),
        ("category", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
         ["smoking_status"]),
    ])
    return make_pipeline(preprocess, StandardScaler(),
                         PCA(n_components=0.95, svd_solver="full") if pca else "passthrough",
                         model)


def evaluate(df):
    if "gender" in df:
        df = df.loc[df.gender != "Other"]
    if set(df.stroke) != {0, 1}:
        raise ValueError("Expected both binary labels, 0 and 1")
    x = df[FEATURES].copy()
    x["smoking_status"] = x.smoking_status.fillna("Unknown")
    train, test, y, truth = train_test_split(x, df.stroke, test_size=0.2, random_state=42)
    if min(y.nunique(), truth.nunique()) < 2 or len(y) < 5:
        raise ValueError("The split needs both labels in each set and at least five training rows")
    results = []
    for pca in (False, True):
        balanced = dict(class_weight="balanced", random_state=42)
        models = {
            "logistic": LogisticRegression(max_iter=1000, **balanced),
            "forest": RandomForestClassifier(n_estimators=100, **balanced),
            "knn": KNeighborsClassifier(n_neighbors=5),
            "tree": DecisionTreeClassifier(**balanced),
        }
        for name, model in models.items():
            pred = pipeline(model, pca).fit(train, y).predict(test)
            precision, recall, f1, _ = precision_recall_fscore_support(
                truth, pred, average="binary", zero_division=0)
            tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
            results.append(dict(model=name, pca=pca, precision=precision, recall=recall,
                                f1=f1, accuracy=accuracy_score(truth, pred),
                                tn=tn, fp=fp, fn=fn, tp=tp))
    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    scores = evaluate(pd.read_csv(args.csv) if args.csv else demo())
    args.out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.out / "metrics.csv", index=False)
    print("Local dataset" if args.csv else "Synthetic demo")
    print(scores.round(3).to_string(index=False))
