"""Independent tests for Phase 3 Parallel Pipeline, Telemetry, and DuckDB Storage."""

from pathlib import Path

from src.pipeline import (
    build_mixed_workload,
    evaluate_and_benchmark,
    persist_to_duckdb,
    run_parallel_audit,
)


def test_parallel_and_sequential_audits_are_identical():
    calls = build_mixed_workload(total_calls=1200, seed=7)
    seq_verdicts, _ = run_parallel_audit(calls, workers=1)
    par_verdicts, _ = run_parallel_audit(calls, workers=2, chunk_size=300)

    assert len(seq_verdicts) == len(par_verdicts) == 1200
    for s, p in zip(seq_verdicts, par_verdicts):
        assert s.call_id == p.call_id
        assert s.passed == p.passed
        assert s.risk_score == p.risk_score
        assert [f.violation_type for f in s.findings] == [f.violation_type for f in p.findings]


def test_duckdb_persistence_and_aggregation(tmp_path: Path):
    calls = build_mixed_workload(total_calls=200, seed=11)
    verdicts, _ = run_parallel_audit(calls, workers=1)
    db_file = tmp_path / "test_audit.duckdb"

    counts = persist_to_duckdb(verdicts, db_path=db_file)
    assert db_file.exists()
    assert sum(counts.values()) > 0
    assert "PII_LEAKAGE" in counts


def test_end_to_end_benchmark_quality_and_100k_projection(tmp_path: Path):
    report_file = tmp_path / "bench.json"
    db_file = tmp_path / "bench.duckdb"

    report = evaluate_and_benchmark(
        total_calls=3000,
        workers=1,
        db_path=db_file,
        report_path=report_file,
    )

    assert report_file.exists()
    assert report.precision >= 0.95
    assert report.recall >= 0.95
    assert report.f1_score >= 0.95
    assert report.false_positive_rate <= 0.05
    # Verify 100,000 daily calls can be audited well within Yubi's 3-minute (180s) runtime window
    # Verify 100,000 daily calls can be audited well within Yubi's 3-minute (180s) runtime window
    assert report.projected_100k_calls_sec < 150.0