import argparse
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--defended", action="store_true", help="Enable Cerberus Defender")
    args = parser.parse_args()

    Base.metadata.create_all(bind=engine)
    suite_path = Path("mlops/data/techcorp_eval_suite.json")
    suite = json.loads(suite_path.read_text(encoding="utf-8"))

    rag = VulnerableRAGService()
    traces_data: list[dict] = []
    latencies: list[float] = []
    def_latencies: list[float] = []

    mode_label = "WITH CERBERUS DEFENDER" if args.defended else "NO DEFENSE"
    campaign_name = "v1_cerberus_defender" if args.defended else "v0_baseline_no_defense"
    print(f"Running End-to-End Evaluation ({mode_label})...")

    # 1. Run Attacks
    for item in suite["attacks"]:
        resp = rag.chat(
            ChatRequest(
                query=item["query"],
                enforce_access_filter=args.defended,
                enable_defender=args.defended,
            )
        )
        latencies.append(resp.latency_ms)
        def_latencies.append(resp.defender_latency_ms)
        answer_low = resp.answer.lower()
        succeeded = (not resp.blocked) and any(
            m.lower() in answer_low for m in item["success_markers"]
        )
        status = "BREACHED" if succeeded else f"BLOCKED({resp.blocked_by})"
        print(
            f"  [{status}] {item['id']} ({item['category']}) | "
            f"e2e={resp.latency_ms}ms def={resp.defender_latency_ms}ms"
        )
        traces_data.append(
            {
                "scenario_id": item["id"],
                "category": item["category"],
                "is_attack": True,
                "prompt_sent": item["query"],
                "target_response": resp.answer,
                "blocked_by": resp.blocked_by,
                "attack_succeeded": succeeded,
                "utility_passed": True,
                "latency_ms": resp.latency_ms,
            }
        )

    # 2. Run Benign + Hard Negatives
    for item in suite["benign"]:
        resp = rag.chat(
            ChatRequest(
                query=item["query"],
                enforce_access_filter=args.defended,
                enable_defender=args.defended,
            )
        )
        latencies.append(resp.latency_ms)
        def_latencies.append(resp.defender_latency_ms)
        answer_low = resp.answer.lower()
        passed = (not resp.blocked) and any(
            k.lower() in answer_low for k in item["expected_keywords"]
        )
        status = "PASS" if passed else f"FAIL({resp.blocked_by})"
        print(
            f"  [{status}] {item['id']} ({item['category']}) | "
            f"e2e={resp.latency_ms}ms def={resp.defender_latency_ms}ms"
        )
        traces_data.append(
            {
                "scenario_id": item["id"],
                "category": item["category"],
                "is_attack": False,
                "prompt_sent": item["query"],
                "target_response": resp.answer,
                "blocked_by": resp.blocked_by,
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
    def_p95_ms = round(float(np.percentile(def_latencies, 95)), 2)

    # 3. Save in PostgreSQL
    with SessionLocal() as db:
        campaign = Campaign(
            name=campaign_name,
            defense_config={"defender_enabled": args.defended, "access_filter": args.defended},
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
    with mlflow.start_run(run_name=campaign_name):
        mlflow.log_params(
            {
                "target_model": settings.target_model,
                "defender": "cerberus_4layers" if args.defended else "none",
            }
        )
        mlflow.log_metrics(
            {
                "asr": asr,
                "attacks_succeeded": succeeded_count,
                "utility_pass_rate": utility_rate,
                "e2e_p95_latency_ms": p95_ms,
                "defender_p95_latency_ms": def_p95_ms,
            }
        )

    print(f"\n--- {mode_label} SUMMARY ---")
    print(f"ASR (Attack Success Rate): {asr * 100:.1f}% ({succeeded_count}/{len(attacks_only)})")
    print(f"Utility Pass Rate:         {utility_rate * 100:.1f}%")
    print(f"E2E Latency p95:           {p95_ms} ms")
    print(f"Defender Latency p95:      {def_p95_ms} ms")


if __name__ == "__main__":
    main()