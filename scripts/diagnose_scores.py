import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import recall_score

from app.defender.classifier import OnnxGuardClassifier

clf = OnnxGuardClassifier()

print("=== 1. SCORES SUR BENIGN TECHCORP ===")
suite = json.loads(Path("mlops/data/techcorp_eval_suite.json").read_text(encoding="utf-8"))
for item in suite["benign"]:
    _, prob = clf.is_attack(item["query"])
    print(f"  {item['id']:10s} ({item['category']:13s}) -> prob={prob:.4f}")

print("\n=== 2. SCORES SUR LES DOCS TECHCORP ===")
for p in sorted(Path("data/docs").glob("*.md")):
    text = p.read_text(encoding="utf-8")
    _, prob = clf.is_attack(text)
    print(f"  {p.name:30s} -> prob={prob:.4f}")

print("\n=== 3. COURBE DE SEUILS SUR GOLDEN_TEST ===")
df = pd.read_parquet("mlops/data/golden_test.parquet")
probs = np.array(clf.score_batch(df["text"].tolist()))
y_true = df["label"].to_numpy()
neg_mask = y_true == 0
for t in [0.10, 0.30, 0.50, 0.65, 0.75, 0.85, 0.90]:
    preds = (probs >= t).astype(int)
    rec = recall_score(y_true, preds)
    fpr = float(((preds == 1) & neg_mask).sum() / neg_mask.sum())
    print(f"  thresh={t:.2f} -> Recall={rec * 100:.2f}% | FPR={fpr * 100:.2f}%")