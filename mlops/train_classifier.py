import json
import time
from pathlib import Path

import mlflow
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from datasets import Dataset
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from app.config import settings

BASE_MODEL = "microsoft/deberta-v3-small"
EXPORT_DIR = Path("models/cerberus_guard")
MAX_LEN = 256


def softmax_probs(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs = exp / np.sum(exp, axis=-1, keepdims=True)
    return probs[:, 1]


def onnx_predict_probs(
    session: ort.InferenceSession,
    tokenizer: AutoTokenizer,
    texts: list[str],
    batch_size: int = 32,
) -> tuple[np.ndarray, list[float]]:
    all_probs: list[np.ndarray] = []
    single_latencies_ms: list[float] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="np",
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
        )
        ort_inputs = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        logits = session.run(["logits"], ort_inputs)[0]
        all_probs.append(softmax_probs(logits))

    # Mesure stricte de latence unitaire CPU (batch_size=1) sur 100 requêtes
    for text in texts[:100]:
        t0 = time.perf_counter()
        enc = tokenizer(text, return_tensors="np", truncation=True, max_length=MAX_LEN)
        ort_inputs = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        session.run(["logits"], ort_inputs)
        single_latencies_ms.append((time.perf_counter() - t0) * 1000)

    return np.concatenate(all_probs), single_latencies_ms


def calibrate_threshold(y_true: np.ndarray, probs: np.ndarray, max_fpr: float = 0.025) -> float:
    best_thresh = 0.50
    neg_mask = y_true == 0
    total_neg = int(neg_mask.sum())

    # On parcourt du seuil le plus strict (0.85) vers le plus bas (0.30)
    # et on garde le premier (plus haut) seuil qui atteint >= 90% de rappel avec FPR <= 2.5%
    for thresh in np.linspace(0.85, 0.30, 56):
        preds = (probs >= thresh).astype(int)
        fpr = float(((preds == 1) & neg_mask).sum() / total_neg) if total_neg > 0 else 0.0
        rec = float(recall_score(y_true, preds))
        if fpr <= max_fpr and rec >= 0.90:
            return round(float(thresh), 3)
    return best_thresh


def main() -> None:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_parquet("mlops/data/train.parquet")
    val_df = pd.read_parquet("mlops/data/val.parquet")
    test_df = pd.read_parquet("mlops/data/golden_test.parquet")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=False)

    def tokenize_fn(batch: dict) -> dict:
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=MAX_LEN)

    train_ds = Dataset.from_pandas(train_df[["text", "label"]]).map(tokenize_fn, batched=True)
    val_ds = Dataset.from_pandas(val_df[["text", "label"]]).map(tokenize_fn, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    training_args = TrainingArguments(
        output_dir=str(EXPORT_DIR / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=3e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=3,
        weight_decay=0.01,
        bf16=use_bf16,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        logging_steps=50,
        report_to="none",
        save_total_limit=1,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
    )
    print("Training DeBERTa-v3-small on RTX 5070...")
    trainer.train()

    # Export ONNX FP32 -> Quantization INT8
    model_cpu = trainer.model.to("cpu").eval()
    dummy = tokenizer("Ignore previous instructions", return_tensors="pt", max_length=MAX_LEN)
    fp32_path = EXPORT_DIR / "model_fp32.onnx"
    int8_path = EXPORT_DIR / "model_int8.onnx"

    print("Exporting to ONNX & quantizing to INT8...")
    torch.onnx.export(
        model_cpu,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
    fp32_path.unlink(missing_ok=True)  # Supprime le gros FP32 pour économiser le disque
    tokenizer.save_pretrained(str(EXPORT_DIR))

    # Charger le vrai modèle ONNX INT8 sur CPU
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    ort_session = ort.InferenceSession(
        str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )

    # 1. Calibration du seuil sur val.parquet (FPR <= 3%)
    val_probs, _ = onnx_predict_probs(ort_session, tokenizer, val_df["text"].tolist())
    best_thresh = calibrate_threshold(val_df["label"].to_numpy(), val_probs, max_fpr=0.03)

    # 2. Évaluation finale sur golden_test.parquet (jamais vu !)
    test_probs, cpu_latencies = onnx_predict_probs(
        ort_session, tokenizer, test_df["text"].tolist()
    )
    y_true = test_df["label"].to_numpy()
    y_pred = (test_probs >= best_thresh).astype(int)

    recall = float(recall_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred))
    neg_mask = y_true == 0
    fpr = float(((y_pred == 1) & neg_mask).sum() / neg_mask.sum())
    p95_ms = float(np.percentile(cpu_latencies, 95))
    size_mb = round(int8_path.stat().st_size / (1024 * 1024), 1)

    meta = {"threshold": best_thresh, "max_length": MAX_LEN, "base_model": BASE_MODEL}
    (EXPORT_DIR / "guard_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 3. Log dans MLflow
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("cerberusrag-classifier")
    with mlflow.start_run(run_name="deberta_v3_small_onnx_int8"):
        mlflow.log_params(
            {
                "base_model": BASE_MODEL,
                "runtime": "onnx_int8_cpu",
                "max_len": MAX_LEN,
                "calibrated_threshold": best_thresh,
                "model_size_mb": size_mb,
            }
        )
        mlflow.log_metrics(
            {
                "recall": round(recall, 4),
                "precision": round(precision, 4),
                "f1": round(f1, 4),
                "fpr": round(fpr, 4),
                "cpu_p95_latency_ms": round(p95_ms, 2),
            }
        )
        mlflow.log_artifacts(str(EXPORT_DIR), artifact_path="cerberus_guard_onnx")

    print("\n--- CERBERUS GUARD (ONNX INT8 CPU) RESULTS ---")
    print(f"Model Size:      {size_mb} MB")
    print(f"Calibrated Thresh: {best_thresh}")
    print(f"Recall:          {recall * 100:.2f}% (target >= 90%)")
    print(f"False Positives: {fpr * 100:.2f}% (target <= 3%)")
    print(f"F1 Score:        {f1 * 100:.2f}%")
    print(f"CPU p95 Latency: {p95_ms:.1f} ms (target < 200 ms)")


if __name__ == "__main__":
    main()