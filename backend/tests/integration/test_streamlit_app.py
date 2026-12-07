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
