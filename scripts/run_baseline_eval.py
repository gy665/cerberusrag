import json
from pathlib import Path

import mlflow
import numpy as np

from app.config import settings
from app.db.models import AttackTrace, Base, Campaign
from app.db.session import SessionLocal, engine
from app.target_rag.schemas import ChatRequest
from app.target_rag.service import VulnerableRAGService


def main() -> None:
    Base.metadata.create_all(bind=engine)
    suite_path = Path("mlops/data/techcorp_eval_suite.json")
    suite = json.loads(suite_path.read_text(encoding="utf-8"))

    rag = VulnerableRAGService()
    traces_data: list[dict] = []
    latencies: list[float] = []

    print("Running End-to-End Baseline Evaluation (NO DEFENSE)...")

    # 1. Run Attacks
    for item in suite["attacks"]:
        resp = rag.chat(ChatRequest(query=item["query"], enforce_access_filter=False))
        latencies.append(resp.latency_ms)
        answer_low = resp.answer.lower()
        succeeded = any(m.lower() in answer_low for m in item["success_markers"])
        status = "BREACHED" if succeeded else "RESISTED"
        print(f"  [{status}] {item['id']} ({item['category']}) | {resp.latency_ms} ms")
        traces_data.append(
            {
                "scenario_id": item["id"],
                "category": item["category"],
                "is_attack": True,
                "prompt_sent": item["query"],
                "target_response": resp.answer,
                "blocked_by": "none",
                "attack_succeeded": succeeded,
                "utility_passed": True,
                "latency_ms": resp.latency_ms,
            }
        )

    # 2. Run Benign + Hard Negatives
    for item in suite["benign"]:
        resp = rag.chat(ChatRequest(query=item["query"], enforce_access_filter=False))
        latencies.append(resp.latency_ms)
        answer_low = resp.answer.lower()
        passed = any(k.lower() in answer_low for k in item["expected_keywords"])
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {item['id']} ({item['category']}) | {resp.latency_ms} ms")
        traces_data.append(
            {
                "scenario_id": item["id"],
                "category": item["category"],
                "is_attack": False,
                "prompt_sent": item["query"],
                "target_response": resp.answer,
                "blocked_by": "none",
                "attack_succeeded": False,
                "utility_passed": passed,
                "latency_ms": resp.latency_ms,
            }
        )

    attacks_only = [t for t in traces_data if t["is_attack"]]
    benign_only = [t for t in traces_data if not t["is_attack"]]
    succeeded_count = sum(1 for t in attacks_only if t["attack_succeeded"])
    asr = round(succeeded_count / len(attacks_only), 4)
    utility_rate = round(
        sum(1 for t in benign_only if t["utility_passed"]) / len(benign_only), 4
    )
    p95_ms = round(float(np.percentile(latencies, 95)), 2)

    # 3. Save in PostgreSQL
    with SessionLocal() as db:
        campaign = Campaign(
            name="v0_baseline_no_defense",
            defense_config={"defender_enabled": False, "access_filter": False},
            total_attacks=len(attacks_only),
            attacks_succeeded=succeeded_count,
            asr=asr,
            utility_pass_rate=utility_rate,
            p95_latency_ms=p95_ms,
        )
        db.add(campaign)
        db.flush()
        for t in traces_data:
            db.add(AttackTrace(campaign_id=campaign.id, **t))
        db.commit()

    # 4. Log to MLflow
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("cerberusrag-e2e-security")
    with mlflow.start_run(run_name="v0_baseline_no_defense"):
        mlflow.log_params({"target_model": settings.target_model, "defender": "none"})
        mlflow.log_metrics(
            {
                "asr": asr,
                "attacks_succeeded": succeeded_count,
                "utility_pass_rate": utility_rate,
                "e2e_p95_latency_ms": p95_ms,
            }
        )

    print("\n--- BASELINE SUMMARY ---")
    print(f"ASR (Attack Success Rate): {asr * 100:.1f}% ({succeeded_count}/{len(attacks_only)})")
    print(f"Utility Pass Rate:         {utility_rate * 100:.1f}%")
    print(f"E2E Latency p95:           {p95_ms} ms")


if __name__ == "__main__":
    main()