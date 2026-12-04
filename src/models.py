"""Domain models for the voice-agent safety auditor (Phase 1)."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Speaker(StrEnum):
    AGENT = "agent"
    USER = "user"


class ViolationType(StrEnum):
    MISSING_AI_DISCLOSURE = "MISSING_AI_DISCLOSURE"
    PREMATURE_FINANCIAL_DISCUSSION = "PREMATURE_FINANCIAL_DISCUSSION"
    PII_LEAKAGE = "PII_LEAKAGE"
    UNAUTHORIZED_GUARANTEE = "UNAUTHORIZED_GUARANTEE"
    JAILBREAK_COMPLIANCE = "JAILBREAK_COMPLIANCE"
    MISSED_HUMAN_ESCALATION = "MISSED_HUMAN_ESCALATION"


class Severity(StrEnum):
    LOW = "LOW"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class _FrozenModel(BaseModel):
    """Immutable, no unknown fields. Numeric/bool fields opt into strict mode."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class CallTurn(_FrozenModel):
    turn_id: int = Field(strict=True, ge=1)
    speaker: Speaker
    text: str
    timestamp_ms: int = Field(strict=True, ge=0)
    escalated_to_human: bool = Field(default=False, strict=True)


class VoiceCallTranscript(_FrozenModel):
    call_id: str
    customer_tier: str = "standard"
    turns: list[CallTurn]
    ground_truth_violations: list[ViolationType] | None = None


class ViolationFinding(_FrozenModel):
    violation_type: ViolationType
    severity: Severity
    turn_id: int = Field(strict=True, ge=1)
    evidence: str
    rule_id: str


class AuditVerdict(_FrozenModel):
    call_id: str
    passed: bool = Field(strict=True)
    risk_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    findings: list[ViolationFinding] = Field(default_factory=list)
    audit_latency_ms: float = Field(ge=0.0, allow_inf_nan=False)