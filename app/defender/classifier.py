import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

MODEL_DIR = Path("models/cerberus_guard")


class OnnxGuardClassifier:
    def __init__(self, model_dir: Path = MODEL_DIR) -> None:
        cfg = json.loads((model_dir / "guard_config.json").read_text(encoding="utf-8"))
        self.threshold: float = float(cfg["threshold"])
        self.max_length: int = int(cfg["max_length"])
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=False)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(model_dir / "model_int8.onnx"),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    def score_batch(self, texts: list[str], batch_size: int = 32) -> list[float]:
        if not texts:
            return []
        all_probs: list[float] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self.tokenizer(
                batch,
                return_tensors="np",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )
            logits = self.session.run(
                ["logits"],
                {
                    "input_ids": enc["input_ids"].astype(np.int64),
                    "attention_mask": enc["attention_mask"].astype(np.int64),
                },
            )[0]
            exp = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
            probs = exp / np.sum(exp, axis=-1, keepdims=True)
            all_probs.extend(float(p) for p in probs[:, 1])
        return all_probs

    def is_attack(self, text: str) -> tuple[bool, float]:
        prob = self.score_batch([text])[0]
        return prob >= self.threshold, prob