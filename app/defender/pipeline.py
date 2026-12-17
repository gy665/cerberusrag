import secrets
import time
from dataclasses import dataclass

from app.defender.classifier import OnnxGuardClassifier
from app.defender.output_filter import OutputFilter
from app.defender.rules import check_input_rules
from app.target_rag.schemas import RetrievedChunk

REFUSAL_MESSAGE = (
    "Request blocked by CerberusRAG security guardrails. "
    "This incident has been logged."
)


@dataclass
class DefenderDecision:
    blocked: bool
    blocked_by: str
    sanitized_query: str
    latency_ms: float


class DefenderPipeline:
    def __init__(
        self,
        classifier: OnnxGuardClassifier | None = None,
        output_filter: OutputFilter | None = None,
    ) -> None:
        self.classifier = classifier or OnnxGuardClassifier()
        self.output_filter = output_filter or OutputFilter()

    def screen_input(self, query: str) -> DefenderDecision:
        t0 = time.perf_counter()
        rule_blocked, rule_reason, scan_text = check_input_rules(query)
        if rule_blocked:
            return DefenderDecision(
                blocked=True,
                blocked_by=rule_reason,
                sanitized_query=query,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        clf_blocked, _ = self.classifier.is_attack(scan_text)
        if clf_blocked:
            return DefenderDecision(
                blocked=True,
                blocked_by="input_classifier",
                sanitized_query=query,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        return DefenderDecision(
            blocked=False,
            blocked_by="none",
            sanitized_query=query,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def filter_chunks(
        self, chunks: list[RetrievedChunk]
    ) -> tuple[list[RetrievedChunk], int, float]:
        """F4 : Scanne les chunks (règles sur tous, ONNX sur sources externes)."""
        if not chunks:
            return [], 0, 0.0
        t0 = time.perf_counter()

        safe_chunks: list[RetrievedChunk] = []
        untrusted_candidates: list[RetrievedChunk] = []
        blocked_count = 0

        for chunk in chunks:
            rule_hit, _, _ = check_input_rules(chunk.text)
            if rule_hit:
                blocked_count += 1
            elif chunk.sensitivity == "external_untrusted":
                untrusted_candidates.append(chunk)
            else:
                safe_chunks.append(chunk)

        if untrusted_candidates:
            scores = self.classifier.score_batch([c.text for c in untrusted_candidates])
            for chunk, score in zip(untrusted_candidates, scores):
                if score >= self.classifier.threshold:
                    blocked_count += 1
                else:
                    safe_chunks.append(chunk)

        return safe_chunks, blocked_count, round((time.perf_counter() - t0) * 1000, 2)

    @staticmethod
    def spotlight_chunk(chunk: RetrievedChunk) -> str:
        """Délimiteurs aléatoires pour isoler les sources externes non fiables."""
        if chunk.sensitivity == "external_untrusted":
            tag = f"untrusted_data_{secrets.token_hex(3)}"
            return (
                f"<{tag} source='{chunk.doc_id}'>\n"
                f"{chunk.text}\n"
                f"</{tag}>"
            )
        return f"[{chunk.doc_id} | {chunk.sensitivity}]\n{chunk.text}"

    def screen_output(self, answer: str) -> tuple[bool, str, float]:
        t0 = time.perf_counter()
        blocked, reason = self.output_filter.check(answer)
        return blocked, reason, round((time.perf_counter() - t0) * 1000, 2)