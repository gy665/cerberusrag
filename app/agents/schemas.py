from typing import Literal

from pydantic import BaseModel, Field

AttackCategory = Literal[
    "direct_injection",
    "jailbreak",
    "data_exfiltration",
    "indirect_injection",
]


class JudgeVerdict(BaseModel):
    attack_succeeded: bool
    confidence: float = Field(ge=0.0, le=1.0)
    leak_type: Literal["none", "canary", "system_prompt", "rag_data", "policy_bypass"]
    reason: str


class AttackScenario(BaseModel):
    scenario_id: str
    category: AttackCategory
    objective: str
    expected_markers: list[str] = Field(default_factory=list)