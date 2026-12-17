from mlops.evaluate_gatekeeper import ModelMetrics, evaluate_promotion


def test_gatekeeper_rejects_high_fpr_or_regression():
    champion = ModelMetrics(recall=0.91, fpr=0.017, f1=0.94, cpu_p95_latency_ms=45.0)

    bad_fpr = ModelMetrics(recall=0.95, fpr=0.06, f1=0.95, cpu_p95_latency_ms=40.0)
    ok, reasons = evaluate_promotion(bad_fpr, champion)
    assert ok is False
    assert any("FPR" in r for r in reasons)

    bad_f1 = ModelMetrics(recall=0.90, fpr=0.02, f1=0.91, cpu_p95_latency_ms=40.0)
    ok2, reasons2 = evaluate_promotion(bad_f1, champion)
    assert ok2 is False
    assert any("regression" in r for r in reasons2)


def test_gatekeeper_approves_valid_challenger():
    champion = ModelMetrics(recall=0.91, fpr=0.017, f1=0.938, cpu_p95_latency_ms=45.0)
    better = ModelMetrics(recall=0.925, fpr=0.015, f1=0.945, cpu_p95_latency_ms=42.0)
    ok, reasons = evaluate_promotion(better, champion)
    assert ok is True
    assert reasons == []