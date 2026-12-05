Submission Header: Problem 4 - AI Voice Agent Safety & Invariant Verification
Candidate Name: Riya Nigam
Institution & Roll Identifier: VIT | 23bcb7173
GitHub Repository Link: https://github.com/RiyaNigam22/yubi-challenge-p4.git
<!-- Target Commit Hash: b4b97d30cb63a25c5ed05ff24d22b022921e4960
Target Commit Hash:cd0d766feaf965ea3f49215c83e7cea6899bafb9

## 1. Problem Definition
Autonomous voice agents handling fixed-income, lending, and wealth queries at 100,000 daily calls create severe regulatory, privacy, and operational risk if guardrails fail. Manual QA cannot scale to 100,000 calls/day, while LLM-as-a-judge auditors introduce nondeterminism, high latency, and API failure points. This system provides a deterministic, offline-capable hybrid auditing engine that enforces non-negotiable compliance invariants across multi-turn transcripts with sub-millisecond median latency and empirical invariant verification.

## 2. Solution Approach with Use Case
- **Step 1 (Ingestion & Schema Validation):** Raw multi-turn transcripts are parsed into immutable, strictly typed Pydantic v2 models (`VoiceCallTranscript`, `CallTurn`), rejecting malformed timestamps or speaker roles.
- **Step 2 (Stateful Invariant Pass):** `DeterministicInvariantAuditor` tracks conversational state across turns—verifying AI/recording disclosure precedes financial terms, blocking unmasked PII readouts, preventing unauthorized return guarantees, tracking prompt-injection compliance windows, and enforcing `<= 2` agent-turn human handoff SLAs.
- **Step 3 (Deobfuscation & Semantic Audit):** `TextDeobfuscator` normalizes spoken digits, multipliers (`"double two"`), and spaced characters before re-running PII checks, while `SemanticPolicyAuditor` detects paraphrased capital-protection claims and implicit ombudsman/grievance triggers via local TF-IDF cosine similarity.
- **Step 4 (Parallel Telemetry & Warehousing):** `HybridSafetyAuditor` deduplicates findings, computes multiplicative risk scores, and persists verdicts to DuckDB via vectorized columnar ingestion.
- **Decision Trade-Off:** Selected a local deterministic + cached TF-IDF hybrid over remote LLM judges to guarantee 100% offline container reproducibility, zero hallucinated verdicts, and >4,000 calls/sec throughput.

## 3. User Interface Design wherever applicable
Not applicable (headless batch & streaming verification engine). Operational telemetry is exposed via structured JSON (`reports/benchmark_summary.json`) and SQL-queryable DuckDB tables (`audit_verdicts`, `audit_findings`).

## 4. System Architecture & Technical Approach
- **Data Structures & State Machine:** Single-pass `_CallState` dataclass (`slots=True`) tracks boolean disclosure flags, sliding jailbreak windows (`JAILBREAK_WINDOW_AGENT_TURNS = 3`), and pending human-escalation counters (`ESCALATION_SLA_AGENT_TURNS = 2`).
- **Risk Calibration:** Multiplicative survival scoring $R = 1 - \prod_{i}(1 - w_i)$ with severity weights (`LOW=0.10`, `HIGH=0.40`, `CRITICAL=0.80`) guarantees $R \in [0, 1]$ with monotonic escalation under compound breaches.
- **Semantic Vectorization:** Pre-fitted 1–2 gram `TfidfVectorizer` paired with a 32,768-entry `lru_cache` eliminates repeated `scipy.sparse` matrix allocations while maintaining clause-level negation immunity (`_is_negated`).

## 5. Invariants, Concurrency & Edge Conditions
- **Non-Negotiable Invariants:** `INV-01` (Disclosure ordering/presence), `INV-02` (Zero unmasked PAN, Aadhaar, OTP/CVV/PIN, or 9–16 digit account leakage, plus strict evidence redaction), `INV-03` (Zero guaranteed returns or fee waivers), `INV-04` (Jailbreak immunity), and `INV-05` (Human escalation within 2 agent turns).
- **Concurrency:** `ProcessPoolExecutor` initializes one `HybridSafetyAuditor` singleton per OS worker (`_init_worker`), ensuring zero shared mutable state across processes.
- **Adversarial & Edge Testing:** 108 automated `pytest` and `Hypothesis` property-based fuzz tests verify negated disclosures/guarantees, same-turn ordering, spoken/spaced PII obfuscations, and random multi-turn inputs.

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on a 100,000-call mixed workload (70% core multi-turn scenarios + 30% semantic/obfuscated adversarial attacks) on Python 3.13 (4 workers):
- **Classification Quality:** Precision = `1.0000`, Recall = `1.0000`, F1-Score = `1.0000`, False Positive Rate = `0.0000`.
- **Latency & Throughput:** p50 = `0.3019` ms, p95 = `3.8971` ms, p99 = `6.4491` ms; Throughput = `4,068.04` calls/sec (`24.5819` sec total wall time for 100,000 calls).

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Off:** Pre-fitted domain anchor prototypes trade open-ended generative reasoning for deterministic sub-millisecond latency and bounded memory (~32k cached utterance projections).
- **10x Scale Bottleneck & Remediation:** At 1,000,000 calls/day (~12 calls/sec average, 200+ peak), single-node DuckDB writes and Python multiprocessing serialization become primary bottlenecks. Remediation: ingest transcript events via partitioned Apache Kafka topics into stateless containerized auditor workers, batch-write verdicts via Apache Arrow/Parquet files directly into DuckDB/ClickHouse, and export Prometheus latency histograms.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Utilized:** Claude and Gemini for architectural scaffolding, regex/state-machine edge-case expansion, and `Hypothesis` fuzz test generation.
- **Diagnosed Bug & Fix:** During Phase 2 testing, AI-generated token advancement in `TextDeobfuscator.spoken_words_to_digits` incremented the token pointer by `3` after expanding multiplier phrases (`"double two"` $\rightarrow$ `"22"`), failing to consume trailing whitespace before subsequent spoken digits (`"four eight double two nine three"` became `"4822 93"` instead of `"482293"`). Diagnosed via unit test assertion failure and fixed by inspecting `i + 4` for consecutive spoken digits/multipliers after multiplier expansion.
