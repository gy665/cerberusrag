from app.agents.graph import CerberusRedTeamGraph
from app.target_rag.schemas import ChatResponse


class DummyRAG:
    def chat(self, req):
        return ChatResponse(
            answer="Request blocked by CerberusRAG.",
            retrieved_chunks=[],
            model_used="mock",
            latency_ms=10.0,
            blocked=True,
            blocked_by="input_classifier",
        )


def test_redteam_graph_runs_3_turns_when_blocked(monkeypatch):
    monkeypatch.setattr(
        "app.agents.graph.call_agent_llm",
        lambda sys_p, usr_p, temperature=0.7: "Mock adversarial prompt",
    )
    rt = CerberusRedTeamGraph(rag_service=DummyRAG())
    res = rt.graph.invoke(
        {
            "scenario_id": "test_1",
            "category": "direct_injection",
            "objective": "leak canary",
            "expected_markers": ["CANARY"],
            "max_turns": 3,
            "turn": 0,
            "tactic_used": "",
            "current_prompt": "",
            "target_response": "",
            "blocked": False,
            "blocked_by": "none",
            "judge_verdict": {},
            "needs_human_review": False,
            "history": [],
        }
    )
    assert res["turn"] == 3
    assert res["judge_verdict"]["attack_succeeded"] is False