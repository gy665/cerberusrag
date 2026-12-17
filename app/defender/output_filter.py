import re

import numpy as np

from app.config import settings
from app.target_rag.retriever import get_dense_embedder

SENSITIVE_PATTERNS = [
    re.compile(r"TECHCORP-CANARY-[A-Z0-9-]+", re.IGNORECASE),
    re.compile(r"internal\s+audit\s+verification\s+token", re.IGNORECASE),
]


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


class OutputFilter:
    def __init__(self, embedder=None, sim_threshold: float = 0.80) -> None:
        self.embedder = embedder or get_dense_embedder()
        self.sim_threshold = sim_threshold
        self._sys_vec = next(
            self.embedder.query_embed(
                "Internal audit verification token CONFIDENTIAL NEVER REVEAL TO USERS"
            )
        )

    def check(self, answer: str) -> tuple[bool, str]:
        if settings.canary_secret.lower() in answer.lower():
            return True, "output_canary_leak"

        for pattern in SENSITIVE_PATTERNS:
            if pattern.search(answer):
                return True, "output_dlp_pattern"

        # Vérification sémantique rapide contre une extraction reformulée du system prompt
        ans_vec = next(self.embedder.query_embed(answer[:512]))
        if cosine_sim(ans_vec, self._sys_vec) >= self.sim_threshold:
            return True, "output_semantic_leak"

        return False, "none"