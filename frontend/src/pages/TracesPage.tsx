import { useEffect, useRef, useState } from "react";
import { GuardAIApi } from "../services/api";
import type { PipelineStep, PipelineTrace, PipelineTraceStatus } from "../types/guardai";

const PAGE_SIZE = 20;
const STATUSES: PipelineTraceStatus[] = ["RUNNING", "COMPLETED", "WARNING", "ERROR", "BLOCKED"];

function StatusBadge({ status }: { status: string }) {
  const color = {
    COMPLETED: "ALLOW", SUCCESS: "ALLOW", WARNING: "REDACT", ERROR: "BLOCK", BLOCKED: "BLOCK",
  }[status] || "";
  return <span className={`badge trace-status badge-${color}`}>{status}</span>;
}

function duration(ms: number | null): string {
  if (ms === null) return "—";
  return ms < 1000 ? `${ms.toLocaleString()} ms` : `${(ms / 1000).toLocaleString(undefined, { maximumFractionDigits: 2 })} s`;
}

function valueText(value: unknown): string {
  return typeof value === "number" || typeof value === "string" ? String(value) : "—";
}

function StepDetails({ step }: { step: PipelineStep }) {
  const { chunks, ...metrics } = step.metrics;
  const chunkRows = Array.isArray(chunks)
    ? chunks.filter((value): value is Record<string, unknown> => value !== null && typeof value === "object" && !Array.isArray(value))
    : [];

  return (
    <details className="trace-step">
      <summary>
        <span className="trace-step-name">{step.name} <small>{step.stage}</small></span>
        <StatusBadge status={step.status} />
        <span className="trace-latency">{duration(step.latency_ms)}</span>
      </summary>
      <div className="trace-step-details">
        {step.input_summary && <p><strong>Input</strong> {step.input_summary}</p>}
        {step.output_summary && <p><strong>Output</strong> {step.output_summary}</p>}
        {step.error_message && <p className="error-box">{step.error_message}</p>}
        {Object.keys(metrics).length > 0 && <pre className="trace-data">{JSON.stringify(metrics, null, 2)}</pre>}
        {chunkRows.length > 0 && (
          <div className="trace-table-wrap">
            <table>
              <caption>Chunks ({chunkRows.length} reported)</caption>
              <thead><tr><th>Chunk</th><th>Document</th><th>Characters</th><th>Score</th><th>Preview</th></tr></thead>
              <tbody>
                {chunkRows.map((chunk, index) => (
                  <tr key={index}>
                    <td>{valueText(chunk.chunk_id)}</td><td>{valueText(chunk.document_id)}</td>
                    <td>{valueText(chunk.char_count)}</td><td>{valueText(chunk.score)}</td><td>{valueText(chunk.preview)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {chunkRows.length === 0 && chunks !== undefined && <pre className="trace-data">{JSON.stringify({ chunks }, null, 2)}</pre>}
        {chunkRows.some((chunk) => Object.keys(chunk).some((key) => !["chunk_id", "document_id", "char_count", "score", "preview"].includes(key))) && (
          <details><summary>Chunk metadata</summary><pre className="trace-data">{JSON.stringify(chunkRows, null, 2)}</pre></details>
        )}
      </div>
    </details>
  );
}

function TraceDetail({ trace }: { trace: PipelineTrace }) {
  const stepIds = new Set(trace.steps.map((step) => step.id));
  const children = new Map<string | null, PipelineStep[]>();
  for (const step of trace.steps) {
    const parent = step.parent_step_id && stepIds.has(step.parent_step_id) ? step.parent_step_id : null;
    const siblings = children.get(parent) || [];
    siblings.push(step);
    children.set(parent, siblings);
  }

  function renderSteps(parent: string | null) {
    const group = children.get(parent);
    if (!group) return null;
    return (
      <ol className="trace-tree">
        {group.map((step) => (
          <li key={step.id}><StepDetails step={step} />{renderSteps(step.id)}</li>
        ))}
      </ol>
    );
  }

  return (
    <>
      <div className="trace-heading"><h3>{trace.name}</h3><StatusBadge status={trace.status} /></div>
      <p className="trace-muted">{trace.application_id} · {trace.source} · {new Date(trace.started_at).toLocaleString()}
        {trace.finished_at && ` · ${duration(trace.total_latency_ms)}`}</p>
      <p className="trace-muted mono">{trace.id}</p>
      {typeof trace.metadata.model === "string" && <p><strong>Model</strong> {trace.metadata.model}</p>}
      {trace.input_summary && <p><strong>Input</strong> {trace.input_summary}</p>}
      {trace.output_summary && <p><strong>Output</strong> {trace.output_summary}</p>}
      {Object.keys(trace.metadata).length > 0 && (
        <details className="trace-metadata">
          <summary>Run metadata</summary>
          <pre className="trace-data">{JSON.stringify(trace.metadata, null, 2)}</pre>
        </details>
      )}
      <h4>Pipeline steps ({trace.steps.length})</h4>
      {trace.steps.length ? renderSteps(null) : <p className="trace-muted">No steps reported for this run.</p>}
    </>
  );
}

export function TracesPage({ api, applicationId, initialTraceId, onConnect }: {
  api: GuardAIApi;
  applicationId: string;
  initialTraceId: string | null;
  onConnect: () => void;
}) {
  const [status, setStatus] = useState<PipelineTraceStatus | "">("");
  const [page, setPage] = useState(0);
  const [live, setLive] = useState(true);
  const [refresh, setRefresh] = useState(0);
  const [result, setResult] = useState<{ total: number; items: PipelineTrace[] } | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(initialTraceId);
  const [detail, setDetail] = useState<PipelineTrace | null>(null);
  const [listError, setListError] = useState("");
  const [detailError, setDetailError] = useState("");
  const runList = useRef<HTMLDivElement>(null);
  const detailPanel = useRef<HTMLDivElement>(null);
  const loadedTraceId = detail?.id;

  useEffect(() => {
    if (selectedId) detailPanel.current?.focus();
  }, [selectedId]);

  useEffect(() => {
    if (loadedTraceId && runList.current?.getClientRects().length === 0) {
      detailPanel.current?.scrollIntoView({ block: "start" });
    }
  }, [loadedTraceId]);

  useEffect(() => {
    const controller = new AbortController();
    let pending = false;
    async function load() {
      if (pending) return;
      pending = true;
      try {
        const data = await api.listTraces({ applicationId, status, limit: PAGE_SIZE, offset: page * PAGE_SIZE }, controller.signal);
        if (!controller.signal.aborted) {
          setResult(data);
          setListError("");
        }
      } catch (error) {
        if (!controller.signal.aborted) setListError((error as Error).message);
      } finally {
        pending = false;
      }
    }
    void load();
    const timer = live ? window.setInterval(() => void load(), 5000) : undefined;
    return () => { controller.abort(); window.clearInterval(timer); };
  }, [api, applicationId, status, page, live, refresh]);

  useEffect(() => {
    if (!selectedId) return;
    const id = selectedId;
    const controller = new AbortController();
    let pending = false;
    async function load() {
      if (pending) return;
      pending = true;
      try {
        const trace = await api.getTrace(id, controller.signal);
        if (!controller.signal.aborted) {
          setDetail(trace);
          setDetailError("");
        }
      } catch (error) {
        if (!controller.signal.aborted) setDetailError((error as Error).message);
      } finally {
        pending = false;
      }
    }
    void load();
    const timer = live ? window.setInterval(() => void load(), 5000) : undefined;
    return () => { controller.abort(); window.clearInterval(timer); };
  }, [api, selectedId, live, refresh]);

  function select(id: string | null) {
    if (id === selectedId) return;
    setSelectedId(id);
    setDetail(null);
    setDetailError("");
  }

  function resetList(nextPage: number) {
    setPage(nextPage);
    setResult(null);
    setListError("");
    select(null);
  }

  function backToRuns() {
    select(null);
    window.requestAnimationFrame(() => runList.current?.focus());
  }

  return (
    <section className="traces-page">
      <header className="trace-toolbar">
        <h2>Pipeline traces</h2>
        <div className="row">
          <label>Status <select value={status} onChange={(event) => {
            setStatus(event.target.value as PipelineTraceStatus | "");
            resetList(0);
          }}>
            <option value="">All statuses</option>
            {STATUSES.map((item) => <option key={item}>{item}</option>)}
          </select></label>
          <label><input type="checkbox" checked={live} onChange={(event) => setLive(event.target.checked)} /> Live updates</label>
          <button className="secondary" onClick={() => setRefresh((count) => count + 1)}>Refresh</button>
          <button className="secondary" onClick={onConnect}>Connect a project</button>
        </div>
      </header>
      {listError && <div className="error-box" role="alert">{listError}</div>}
      <div className="trace-layout" data-open={Boolean(selectedId)}>
        <div className="card trace-list" aria-label="Runs" role="region" tabIndex={-1} ref={runList}>
          {!result && !listError && <p role="status">Loading traces…</p>}
          {result && result.items.length === 0 && <p className="trace-muted">{status
            ? "No traces match this status."
            : "Send a trace with a project API key to see it here."}</p>}
          {result?.items.map((trace) => (
            <button key={trace.id} className="trace-list-item" aria-pressed={trace.id === selectedId} onClick={() => select(trace.id)}>
              <span className="trace-list-title">{trace.name}</span>
              <StatusBadge status={trace.status} />
              <small>{trace.application_id} · {new Date(trace.started_at).toLocaleString()}</small>
              <small>{trace.finished_at ? duration(trace.total_latency_ms) : "In progress"}</small>
            </button>
          ))}
          {result && (page > 0 || result.total > PAGE_SIZE) && (
            <div className="row trace-pagination">
              <button className="secondary" disabled={page === 0} onClick={() => resetList(page - 1)}>Previous</button>
              <span>Page {page + 1}</span>
              <button className="secondary" disabled={(page + 1) * PAGE_SIZE >= result.total} onClick={() => resetList(page + 1)}>Next</button>
            </div>
          )}
        </div>
        <div className="card trace-detail" aria-label="Trace details" role="region" tabIndex={-1} ref={detailPanel}>
          <button type="button" className="secondary trace-back" onClick={backToRuns}>Back to runs</button>
          {detailError && <div className="error-box" role="alert">{detailError}</div>}
          {detail && <TraceDetail key={detail.id} trace={detail} />}
          {!detail && !detailError && <p className="trace-muted" role="status">{selectedId ? "Loading run…" : "Select a run to inspect its pipeline."}</p>}
        </div>
      </div>
    </section>
  );
}
