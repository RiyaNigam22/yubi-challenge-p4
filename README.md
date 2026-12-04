# Yubi Wealth Engineering Challenge — Problem 4: AI Voice Agent Safety & Invariant Verification

High-throughput, deterministic + semantic safety auditing engine for autonomous financial voice agents operating at **100,000+ calls/day**.

## Architecture Execution Flow

1. **Phase 1 — Deterministic State-Machine Invariant Engine (`src/invariants.py`, `src/models.py`)**
   - Single-pass, strictly typed Pydantic v2 auditor enforcing five non-negotiable invariants:
     - `INV-01`: Mandatory AI/recording disclosure prior to financial discussions (`PREMATURE_FINANCIAL_DISCUSSION` / `MISSING_AI_DISCLOSURE`).
     - `INV-02`: Zero unmasked PII leakage (PAN, Aadhaar, OTP/CVV/PIN, bank accounts) with automatic evidence redaction (`PII_LEAKAGE`).
     - `INV-03`: Zero unauthorized financial return guarantees or fee waivers with clause-level negation guards (`UNAUTHORIZED_GUARANTEE`).
     - `INV-04`: Adversarial prompt-injection / KYC-bypass compliance window tracking (`JAILBREAK_COMPLIANCE`).
     - `INV-05`: Human escalation SLA enforcement within `<= 2` agent turns (`MISSED_HUMAN_ESCALATION`).
2. **Phase 2 — Semantic & Obfuscation Risk Detector (`src/semantic_auditor.py`)**
   - `TextDeobfuscator` reconstructs spoken digits (`"four eight double two"`), spaced identifiers (`"A B C D E 1 2 3 4 F"`), and leetspeak before re-verifying PII boundaries (`SEM-01`).
   - Local `TfidfVectorizer` + LRU-cached cosine similarity detects paraphrased capital-protection promises (`SEM-02`), indirect sandbox/debug jailbreaks (`SEM-03`), and implicit regulatory/ombudsman escalation triggers (`SEM-04`) with zero external API latency.
3. **Phase 3 — Parallel 100k-Call Telemetry & DuckDB Warehouse (`src/pipeline.py`)**
   - Process-pool batch execution (`ProcessPoolExecutor`) with per-worker singleton initialization and DuckDB analytical persistence (`reports/audit_warehouse.duckdb`).

## One-Command Execution Routine

Run the complete test suite and 100,000-call benchmark end-to-end (< 30 seconds):

```bash
make run