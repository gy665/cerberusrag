import sys

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from pydantic import BaseModel

from app.config import settings

MODEL_NAME = "cerberus-prompt-guard"


class ModelMetrics(BaseModel):
    recall: float
    fpr: float
    f1: float
    cpu_p95_latency_ms: float


def evaluate_promotion(
    challenger: ModelMetrics,
    champion: ModelMetrics | None = None,
) -> tuple[bool, list[str]]:
    """Logique pure du Gatekeeper (F7) : testable unitairement sans MLflow."""
    reasons: list[str] = []

    if challenger.recall < 0.90:
        reasons.append(f"Recall {challenger.recall:.4f} < 0.90")
    if challenger.fpr > 0.03:
        reasons.append(f"FPR {challenger.fpr:.4f} > 0.03")
    if challenger.cpu_p95_latency_ms >= 200.0:
        reasons.append(f"CPU p95 {challenger.cpu_p95_latency_ms:.1f}ms >= 200ms")

    if champion is not None:
        if challenger.f1 < champion.f1 - 0.005:
            reasons.append(
                f"F1 regression vs @champion: {challenger.f1:.4f} < {champion.f1:.4f}"
            )

    return len(reasons) == 0, reasons


def main() -> None:
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    exp = client.get_experiment_by_name("cerberusrag-classifier")
    if exp is None:
        raise RuntimeError("Experiment 'cerberusrag-classifier' not found in MLflow.")

    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string="params.runtime = 'onnx_int8_cpu'",
        order_by=["start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise RuntimeError("No ONNX INT8 training run found in MLflow.")

    latest_run = runs[0]
    m = latest_run.data.metrics
    challenger_metrics = ModelMetrics(
        recall=m["recall"],
        fpr=m["fpr"],
        f1=m["f1"],
        cpu_p95_latency_ms=m["cpu_p95_latency_ms"],
    )

    try:
        client.get_registered_model(MODEL_NAME)
    except MlflowException:
        client.create_registered_model(MODEL_NAME)

    champion_metrics: ModelMetrics | None = None
    try:
        champ_mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
        champ_run = client.get_run(champ_mv.run_id)
        cm = champ_run.data.metrics
        champion_metrics = ModelMetrics(
            recall=cm["recall"],
            fpr=cm["fpr"],
            f1=cm["f1"],
            cpu_p95_latency_ms=cm["cpu_p95_latency_ms"],
        )
    except MlflowException:
        print("No existing @champion model found. First registration candidate.")

    approved, reasons = evaluate_promotion(challenger_metrics, champion_metrics)

    mv = client.create_model_version(
        name=MODEL_NAME,
        source=f"{latest_run.info.artifact_uri}/cerberus_guard_onnx",
        run_id=latest_run.info.run_id,
    )

    print(f"Challenger v{mv.version} metrics: {challenger_metrics.model_dump()}")
    if champion_metrics:
        print(f"Current @champion metrics:  {champion_metrics.model_dump()}")

    if not approved:
        print("\n[REJECTED BY GATEKEEPER F7] Model NOT promoted to @champion:")
        for r in reasons:
            print(f"  - {r}")
        sys.exit(1)

    client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
    print(f"\n[APPROVED] Model {MODEL_NAME} v{mv.version} promoted to @champion!")


if __name__ == "__main__":
    main()