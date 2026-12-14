"""Smoke and interactive AppTest checks for the Streamlit Community Cloud entrypoint."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


STREAMLIT_APP_PATH = Path(__file__).resolve().parents[3] / "streamlit_app.py"


def test_streamlit_app_boots_and_runs_all_evaluation_tabs():
    at = AppTest.from_file(str(STREAMLIT_APP_PATH), default_timeout=45)
    at.run()
    assert not at.exception

    # Click primary RAG Pipeline Audit button on starter 15-issue fixture + trace
    rag_btn = next(b for b in at.button if b.label == "Run RAG Pipeline Audit")
    rag_btn.click().run(timeout=45)
    assert not at.exception
    assert any(m.label == "RAG Report Score" for m in at.metric)

    # Click Golden Reliability Benchmark button
    rel_btn = next(b for b in at.button if b.label == "Run Golden Reliability Benchmark")
    rel_btn.click().run(timeout=45)
    assert not at.exception
    assert any(m.label == "Evaluator F1" for m in at.metric)

    # Click Scan Text button in Playground tab
    scan_btn = next(b for b in at.button if b.label == "Scan Text")
    scan_btn.click().run(timeout=30)
    assert not at.exception
    assert any(m.label == "Gateway Decision" for m in at.metric)

    # Verify Connected Chatbot Project option renders cleanly in Mode A
    mode_sb = next(s for s in at.selectbox if s.label == "Overall Evaluation Mode")
    mode_sb.select("connected").run(timeout=15)
    assert not at.exception
    assert any(ti.label == "Chatbot Endpoint URL" for ti in at.text_input)

    # Verify Pipeline Traces tab renders cleanly
    traces_btn = next(b for b in at.button if b.label == "Refresh Traces")
    traces_btn.click().run(timeout=20)
    assert not at.exception
    assert any(m.label == "Total Traces" for m in at.metric)

    # Verify Live Activity & Tool Monitor tab renders cleanly
    refresh_btn = next(b for b in at.button if b.label == "Refresh Live Activity")
    refresh_btn.click().run(timeout=20)
    assert not at.exception
    assert any(m.label == "Ongoing Operations" for m in at.metric)


def test_streamlit_app_evaluates_real_st_nested_export_without_error():
    fixture_path = Path(__file__).resolve().parents[1] / "fixtures" / "researchlens_st_nested_export.json"
    at = AppTest.from_file(str(STREAMLIT_APP_PATH), default_timeout=45)
    at.run()
    assert not at.exception

    rag_area = next(t for t in at.text_area if t.label == "ResearchLens Report JSON")
    rag_area.set_value(fixture_path.read_text(encoding="utf-8"))
    trace_area = next(t for t in at.text_area if t.label == "Optional LangSmith Trace JSON")
    trace_area.set_value("")

    rag_btn = next(b for b in at.button if b.label == "Run RAG Pipeline Audit")
    rag_btn.click().run(timeout=45)
    assert not at.exception
    assert not at.error
    score_metric = next(m for m in at.metric if m.label == "RAG Report Score")
    assert score_metric.delta == "FAILED"


def test_streamlit_traces_tab_displays_embedded_traces_and_remote_env_default(tmp_path, monkeypatch):
    from backend.app.config import get_settings
    from backend.app.database.repositories import PipelineTraceRepository
    from backend.app.database.seed import seed_development_data
    from backend.app.database.session import get_session_factory, init_db, reset_engine

    db_url = f"sqlite:///{(tmp_path / 'st_traces.db').as_posix()}"
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("DATABASE_URL", db_url)
    get_settings.cache_clear()
    reset_engine(db_url)
    init_db()
    with get_session_factory()() as db:
        seed_development_data(db)
        repo = PipelineTraceRepository(db)
        trace = repo.ensure_trace(
            tenant_id="tenant-alpha",
            application_id="app-researchlens",
            user_id="user-alpha-1",
            name="RAG Retrieval & DB Store",
            status="RUNNING",
            input_summary="query='How does CRAG work?'",
        )
        repo.upsert_step(
            trace=trace,
            stage="retrieval",
            name="Semantic vector search",
            status="SUCCESS",
            latency_ms=14.2,
            metrics={"chunks": [{"chunk_id": "c1", "document_id": "crag-paper", "score": 0.91}]},
        )
        repo.upsert_step(
            trace=trace,
            stage="db_store",
            name="Persist vector embeddings",
            status="SUCCESS",
            latency_ms=9.5,
            metrics={"database": "postgres", "records_written": 1},
        )
        repo.complete_trace(trace=trace, status="COMPLETED", output_summary="Stored and answered.")
        db.commit()

    try:
        at = AppTest.from_file(str(STREAMLIT_APP_PATH), default_timeout=45)
        at.run()
        assert not at.exception
        assert any(m.label == "Total Traces" and str(m.value) == "1" for m in at.metric)
        assert any(s.label == "Inspect Pipeline Trace" and len(s.options) == 1 for s in at.selectbox)

        # Verify setting GUARDAI_API_URL switches Execution Engine default to Remote FastAPI Backend
        monkeypatch.setenv("GUARDAI_API_URL", "https://api.example.com")
        at_remote = AppTest.from_file(str(STREAMLIT_APP_PATH), default_timeout=45)
        at_remote.run()
        assert not at_remote.exception
        engine_radio = next(r for r in at_remote.radio if r.label == "Execution Engine")
        assert engine_radio.value == "Remote FastAPI Backend"
    finally:
        get_settings.cache_clear()
        reset_engine(None)
