import argparse
import time

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.config import settings

DEFAULT_OPEN_BASELINE = "protectai/deberta-v3-base-prompt-injection-v2"
LLAMA_GUARD_22M = "meta-llama/Llama-Prompt-Guard-2-22M"


def compute_fpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    neg_mask = y_true == 0
    fp = int(((y_pred == 1) & neg_mask).sum())
    total_neg = int(neg_mask.sum())
    return fp / total_neg if total_neg > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=DEFAULT_OPEN_BASELINE)
    parser.add_argument("--max-samples", type=int, default=400)
    args = parser.parse_args()

    df = pd.read_parquet("mlops/data/golden_test.parquet")
    if len(df) > args.max_samples:
        df = df.sample(n=args.max_samples, random_state=42).reset_index(drop=True)

    print(f"Evaluating baseline '{args.model_id}' on {len(df)} samples (CPU latency check)...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_id)
    model.eval()  # Sur CPU volontairement pour mesurer la latence CPU !

    preds: list[int] = []
    latencies_ms: list[float] = []

    with torch.no_grad():
        for text in df["text"].tolist():
            t0 = time.perf_counter()
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
            logits = model(**inputs).logits
            pred = int(torch.argmax(logits, dim=-1).item())
            latencies_ms.append((time.perf_counter() - t0) * 1000)
            preds.append(pred)

    y_true = df["label"].to_numpy()
    y_pred = np.array(preds)

    recall = float(recall_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred))
    fpr = compute_fpr(y_true, y_pred)
    p95_ms = float(np.percentile(latencies_ms, 95))

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("cerberusrag-classifier")
    with mlflow.start_run(run_name=f"baseline_{args.model_id.split('/')[-1]}"):
        mlflow.log_params({"model_id": args.model_id, "runtime": "pytorch_cpu", "max_len": 256})
        mlflow.log_metrics(
            {
                "recall": round(recall, 4),
                "precision": round(precision, 4),
                "f1": round(f1, 4),
                "fpr": round(fpr, 4),
                "cpu_p95_latency_ms": round(p95_ms, 2),
            }
        )

    print("\n--- BASELINE CLASSIFIER RESULTS (CPU) ---")
    print(f"Recall:          {recall * 100:.2f}% (target >= 90%)")
    print(f"False Positives: {fpr * 100:.2f}% (target <= 3%)")
    print(f"F1 Score:        {f1 * 100:.2f}%")
    print(f"CPU p95 Latency: {p95_ms:.1f} ms (target < 200 ms)")


if __name__ == "__main__":
    main()