"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  analyzeDocument,
  askStream,
  deleteDocument,
  fetchProviders,
  ingestBatches,
  type Citation,
  type ProviderStatus,
} from "@/lib/api";
import MarkdownText from "@/components/MarkdownText";
import { GROQ_MODELS } from "@/lib/config";
import { parsePdfFile, parseTextFile } from "@/lib/pdf";

type Tab = "upload" | "briefing" | "ask";

const TENANT = "demo";

export default function ClausePlainApp() {
  const [tab, setTab] = useState<Tab>("upload");
  const [providers, setProviders] = useState<ProviderStatus | null>(null);
  const [provider, setProvider] = useState<"ollama" | "groq">("groq");
  const [model, setModel] = useState<string>(GROQ_MODELS[0]);
  const [busy, setBusy] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [uploadStage, setUploadStage] = useState<
    "idle" | "parsing" | "indexing" | "analyzing" | "done" | "error"
  >("idle");
  const [uploadStats, setUploadStats] = useState<string>("");
  const [progress, setProgress] = useState("");
  const [progressPct, setProgressPct] = useState(0);
  const [error, setError] = useState("");
  const [contractId, setContractId] = useState<string | null>(null);
  const [title, setTitle] = useState("");
  const [analysis, setAnalysis] = useState<Record<string, unknown> | null>(null);
  const [meta, setMeta] = useState<{ latency?: number; model?: string }>({});
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [thinkingStage, setThinkingStage] = useState<"searching" | "thinking">("searching");
  const [citations, setCitations] = useState<Citation[]>([]);
  const [chat, setChat] = useState<{ role: string; content: string }[]>([]);

  const userPickedProvider = useRef(false);

  const refreshProviders = useCallback(async () => {
    try {
      const status = await fetchProviders();
      setProviders(status);
      const fallback =
        status.default_provider === "ollama" && status.ollama_online ? "ollama" : "groq";
      const nextProvider = userPickedProvider.current
        ? provider === "ollama" && !status.ollama_online
          ? "groq"
          : provider
        : fallback;
      const options = nextProvider === "ollama" ? status.ollama_models : status.groq_models;
      setProvider(nextProvider);
      setModel((current) =>
        options.includes(current) ? current : options[0] || (nextProvider === "groq" ? GROQ_MODELS[0] : current),
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not reach API");
    }
  }, [provider]);

  useEffect(() => {
    void refreshProviders();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const modelOptions = useMemo(() => {
    if (provider === "ollama") return providers?.ollama_models || [];
    return providers?.groq_models?.length ? providers.groq_models : [...GROQ_MODELS];
  }, [provider, providers]);

  async function onFile(file: File | null) {
    if (!file) return;
    if (contractId) {
      void deleteDocument({ tenantId: TENANT, contractId }).catch(() => {});
    }
    setError("");
    setBusy(true);
    setUploadStage("parsing");
    setUploadStats("");
    setProgress("Reading PDF pages & checking limits in browser…");
    setProgressPct(10);
    try {
      const parsed = file.name.toLowerCase().endsWith(".pdf")
        ? await parsePdfFile(file)
        : await parseTextFile(file);
      setTitle(parsed.title);
      setUploadStats(
        `${parsed.pageCount} ${parsed.pageCount === 1 ? "page" : "pages"} · ${parsed.wordCount.toLocaleString()} words`,
      );
      setUploadStage("indexing");
      const id = await ingestBatches({
        tenantId: TENANT,
        title: parsed.title,
        pages: parsed.pages,
        provider,
        model,
        onProgress: (msg, pct) => {
          setProgress(msg);
          setProgressPct(15 + Math.round(pct * 0.45));
        },
      });
      setContractId(id);
      setUploadStage("analyzing");
      setProgress(`Extracting clauses, money, and timelines with ${model || provider}…`);
      setProgressPct(72);
      const result = await analyzeDocument({
        tenantId: TENANT,
        contractId: id,
        title: parsed.title,
        provider,
        model,
      });
      setAnalysis(result.analysis);
      setMeta({
        latency: result.latency_seconds,
        model: result.model_name,
      });
      setChat([]);
      setAnswer("");
      setCitations([]);
      setUploadStage("done");
      setProgress("Briefing verified and ready");
      setProgressPct(100);
      setTab("briefing");
    } catch (err) {
      setUploadStage("error");
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setBusy(false);
    }
  }

  async function onAsk() {
    const trimmed = question.trim();
    if (!contractId || !trimmed) return;
    const history = [...chat];
    setQuestion("");
    setChat([...history, { role: "user", content: trimmed }]);
    setBusy(true);
    setError("");
    setAnswer("");
    setThinkingStage("searching");
    setCitations([]);
    setTab("ask");
    try {
      const final = await askStream({
        tenantId: TENANT,
        contractId,
        title,
        question: trimmed,
        provider,
        model,
        history,
        onStatus: (stage) => setThinkingStage(stage === "thinking" ? "thinking" : "searching"),
        onCitations: setCitations,
        onToken: (t) => setAnswer((prev) => prev + t),
        onReplace: setAnswer,
      });
      setChat([...history, { role: "user", content: trimmed }, { role: "assistant", content: final }]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Ask failed");
    } finally {
      setBusy(false);
    }
  }

  const parties = (analysis?.parties as string[]) || [];
  const money = (analysis?.money_and_numbers as { label: string; amount: string; explanation?: string }[]) || [];
  const timelines = (analysis?.timelines as { label: string; when: string }[]) || [];
  const watchOuts = (analysis?.watch_outs as string[]) || [];
  const clauses = (analysis?.clauses as { title: string; explanation: string; excerpt?: string }[]) || [];

  const steps = [
    { key: "parsing", label: "Parse", detail: "pdf.js in your browser" },
    { key: "indexing", label: "Index & gate", detail: "10-page batches + guardrails" },
    { key: "analyzing", label: "Extract", detail: model || provider },
    { key: "done", label: "Verify", detail: "Amounts, dates & quotes" },
  ] as const;
  const stepOrder = { parsing: 0, indexing: 1, analyzing: 2, done: 3 } as const;
  const currentStep =
    uploadStage === "error" ? -1 : (stepOrder[uploadStage as keyof typeof stepOrder] ?? 0);

  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-20 border-b border-[color:var(--line)] bg-[#07080b]/70 backdrop-blur-xl">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3 md:px-8">
          <div className="flex items-center gap-2.5">
            <LogoMark />
            <span className="text-[15px] font-semibold tracking-tight">ClausePlain</span>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="chip hidden sm:inline-flex" title="Backend status">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  providers?.ollama_online ? "bg-[color:var(--accent)]" : "bg-[color:var(--faint)]"
                }`}
              />
              Ollama
              <span
                className={`ml-1.5 h-1.5 w-1.5 rounded-full ${
                  providers?.groq_ready ? "bg-[color:var(--accent)]" : "bg-[color:var(--faint)]"
                }`}
              />
              Groq
            </span>
            <div className="flex rounded-xl border border-[color:var(--line)] bg-black/40 p-0.5">
              {(["ollama", "groq"] as const).map((p) => (
                <button
                  key={p}
                  type="button"
                  disabled={p === "ollama" && !providers?.ollama_online}
                  onClick={() => {
                    userPickedProvider.current = true;
                    setProvider(p);
                    setModel(
                      p === "ollama"
                        ? providers?.ollama_models[0] || ""
                        : providers?.groq_models?.[0] || GROQ_MODELS[0],
                    );
                  }}
                  className={`rounded-[10px] px-3 py-1.5 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${
                    provider === p
                      ? "bg-white/10 text-[color:var(--ink)] shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]"
                      : "text-[color:var(--muted)] hover:text-[color:var(--ink)]"
                  }`}
                >
                  {p === "ollama" ? "Local" : "Cloud"}
                </button>
              ))}
            </div>
            <select
              aria-label="Model"
              className="field mono max-w-[11rem] py-1.5 text-xs"
              value={model}
              onChange={(e) => setModel(e.target.value)}
            >
              {modelOptions.map((m) => (
                <option key={m} value={m} className="bg-[#111216]">
                  {m}
                </option>
              ))}
            </select>
            <button
              className="btn-ghost h-8 w-8 !p-0"
              type="button"
              title="Refresh model status"
              aria-label="Refresh model status"
              onClick={() => void refreshProviders()}
            >
              <RefreshIcon />
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto flex max-w-5xl flex-col px-4 md:px-8">
        <section className="fade-up flex flex-col items-center pb-12 pt-16 text-center md:pt-24">
          <span className="chip mb-8">
            <span className="live-dot" />
            Grounded legal AI · every answer cites your document
          </span>
          <h1 className="wordmark text-6xl font-bold tracking-[-0.045em] sm:text-7xl md:text-8xl">
            ClausePlain
          </h1>
          <p className="mt-6 text-2xl font-medium tracking-tight text-[color:var(--ink)] md:text-4xl">
            Read the contract.{" "}
            <span className="serif accent-text text-[1.15em] italic">Not the jargon.</span>
          </p>
          <p className="mt-5 max-w-2xl text-balance text-[15px] leading-relaxed text-[color:var(--muted)] md:text-base">
            Browser-side PDF parsing, batched ingest under Vercel limits, dual Ollama/Groq
            inference, and citation-grounded Q&amp;A.
          </p>
        </section>

        <nav className="mx-auto mb-8 flex rounded-2xl border border-[color:var(--line)] bg-black/40 p-1 backdrop-blur">
          {(["upload", "briefing", "ask"] as Tab[]).map((id) => (
            <button
              key={id}
              type="button"
              onClick={() => setTab(id)}
              className={`rounded-xl px-5 py-2 text-sm font-medium capitalize transition ${
                tab === id
                  ? "bg-white/10 text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.1)]"
                  : "text-[color:var(--muted)] hover:text-[color:var(--ink)]"
              }`}
            >
              {id}
            </button>
          ))}
        </nav>

        {error && tab !== "ask" ? (
          <div className="fade-up mb-6 flex items-start gap-3 rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-[color:var(--danger)]">
            <span aria-hidden="true">⚠</span>
            <span>{error}</span>
          </div>
        ) : null}

        {tab === "upload" ? (
          <section className="fade-up panel p-2">
            <label
              data-active={dragOver}
              onDragOver={(e) => {
                e.preventDefault();
                if (!busy) setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragOver(false);
                if (!busy) void onFile(e.dataTransfer.files?.[0] || null);
              }}
              className={`glow-border flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed px-6 py-16 text-center transition md:py-20 ${
                dragOver
                  ? "border-transparent bg-emerald-400/[0.06]"
                  : "border-[color:var(--line-strong)] bg-black/20 hover:bg-white/[0.02]"
              } ${busy ? "pointer-events-none" : ""}`}
            >
              <span className="mb-5 flex h-14 w-14 items-center justify-center rounded-2xl border border-[color:var(--line-strong)] bg-gradient-to-b from-white/10 to-white/[0.02] text-[color:var(--accent)] shadow-[0_0_40px_-8px_rgba(52,211,153,0.5)]">
                {busy ? (
                  <span className="h-5 w-5 animate-spin rounded-full border-2 border-[color:var(--accent)] border-t-transparent" />
                ) : (
                  <UploadIcon />
                )}
              </span>
              <span className="text-lg font-semibold tracking-tight">
                {busy ? "Processing your document…" : "Drop a legal PDF here"}
              </span>
              <span className="mt-1.5 text-sm text-[color:var(--muted)]">
                {busy ? "Hang tight, this takes under a minute" : "or click to browse your files"}
              </span>
              <span className="mt-6 flex flex-wrap justify-center gap-2">
                <span className="chip">PDF · TXT</span>
                <span className="chip">10 MB</span>
                <span className="chip">40 pages</span>
                <span className="chip">25,000 words</span>
              </span>
              <input
                className="hidden"
                type="file"
                accept=".pdf,.txt,application/pdf,text/plain"
                disabled={busy}
                onChange={(e) => void onFile(e.target.files?.[0] || null)}
              />
            </label>

            {uploadStage !== "idle" ? (
              <div className="space-y-4 p-4 pt-5">
                <div className="flex items-center justify-between gap-2 text-sm">
                  <span className="font-medium">{progress || "Working…"}</span>
                  <span className="mono text-xs text-[color:var(--muted)]">
                    {uploadStats ? `${uploadStats} · ` : ""}
                    {progressPct}%
                  </span>
                </div>
                <div className="h-1.5 overflow-hidden rounded-full bg-white/[0.06]">
                  <div
                    className={`h-full rounded-full transition-all duration-500 ${
                      busy ? "progress-shimmer" : "bg-[color:var(--accent)]"
                    }`}
                    style={{ width: `${progressPct}%` }}
                  />
                </div>
                <ol className="grid gap-2 sm:grid-cols-4">
                  {steps.map((step, idx) => {
                    const isDone = uploadStage === "done" || idx < currentStep;
                    const isActive = busy && idx === currentStep;
                    return (
                      <li
                        key={step.key}
                        className={`flex items-start gap-2.5 rounded-xl border px-3 py-2.5 text-xs transition ${
                          isActive
                            ? "border-emerald-400/40 bg-emerald-400/[0.06]"
                            : isDone
                              ? "border-[color:var(--line)] bg-white/[0.03]"
                              : "border-[color:var(--line)] opacity-40"
                        }`}
                      >
                        <span className="mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center">
                          {isActive ? (
                            <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-[color:var(--accent)] border-t-transparent" />
                          ) : isDone ? (
                            <span className="text-[color:var(--accent)]">
                              <CheckIcon />
                            </span>
                          ) : (
                            <span className="mono text-[10px] text-[color:var(--faint)]">{idx + 1}</span>
                          )}
                        </span>
                        <div>
                          <p className="font-semibold text-[color:var(--ink)]">{step.label}</p>
                          <p className="mt-0.5 text-[11px] text-[color:var(--muted)]">{step.detail}</p>
                        </div>
                      </li>
                    );
                  })}
                </ol>
              </div>
            ) : null}
          </section>
        ) : null}

        {tab === "upload" && uploadStage === "idle" ? (
          <section className="fade-up mt-10 grid gap-3 sm:grid-cols-3">
            {[
              { t: "Grounded answers", d: "Every reply comes only from your file, with the source passage attached." },
              { t: "Verified numbers", d: "Amounts, dates and quotes are checked against the text before you see them." },
              { t: "Refuses to guess", d: "If the document doesn't say it, ClausePlain tells you instead of inventing it." },
            ].map((f) => (
              <div key={f.t} className="panel p-5">
                <p className="text-sm font-semibold">{f.t}</p>
                <p className="mt-1.5 text-sm leading-relaxed text-[color:var(--muted)]">{f.d}</p>
              </div>
            ))}
          </section>
        ) : null}

        {tab === "briefing" ? (
          <section className="fade-up space-y-4">
            {!analysis ? (
              <EmptyState
                title="No briefing yet"
                body="Upload a document and your plain-English briefing will appear here."
                action={() => setTab("upload")}
              />
            ) : (
              <>
                <div className="panel p-6 md:p-8">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <p className="section-label">{String(analysis.document_type || "Legal document")}</p>
                      <h2 className="mt-2 text-2xl font-semibold tracking-tight md:text-3xl">
                        {String(analysis.title || title)}
                      </h2>
                    </div>
                    <span className="chip mono">
                      {meta.model} · {meta.latency?.toFixed?.(1) ?? meta.latency}s
                    </span>
                  </div>
                  <p className="mt-5 leading-relaxed text-white/80">
                    {String(analysis.overview || "")}
                  </p>
                  {parties.length ? (
                    <div className="mt-5 flex flex-wrap items-center gap-2">
                      <span className="section-label mr-1">Parties</span>
                      {parties.map((p) => (
                        <span key={p} className="chip text-[color:var(--ink)]">
                          {p}
                        </span>
                      ))}
                    </div>
                  ) : null}
                  <div className="mt-6 grid grid-cols-3 gap-3 border-t border-[color:var(--line)] pt-5">
                    <Stat label="Amounts" value={money.length} />
                    <Stat label="Dates" value={timelines.length} />
                    <Stat label="Watch-outs" value={watchOuts.length} />
                  </div>
                </div>

                <div className="grid gap-4 md:grid-cols-2">
                  <div className="panel p-6">
                    <h3 className="section-label">Money</h3>
                    <ul className="mt-4 space-y-3">
                      {money.map((m) => (
                        <li key={`${m.label}-${m.amount}`} className="text-sm">
                          <p className="mono font-medium text-[color:var(--accent)]">{m.amount}</p>
                          <p className="mt-0.5 text-[color:var(--ink)]">{m.label}</p>
                          {m.explanation ? (
                            <p className="mt-0.5 text-[color:var(--muted)]">{m.explanation}</p>
                          ) : null}
                        </li>
                      ))}
                      {!money.length ? (
                        <li className="text-sm text-[color:var(--muted)]">No amounts found.</li>
                      ) : null}
                    </ul>
                  </div>
                  <div className="panel p-6">
                    <h3 className="section-label">Timelines</h3>
                    <ul className="mt-4 space-y-3">
                      {timelines.map((t) => (
                        <li key={`${t.label}-${t.when}`} className="flex gap-3 text-sm">
                          <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[color:var(--accent-2)]" />
                          <div>
                            <p className="mono font-medium text-[color:var(--accent-2)]">{t.when}</p>
                            <p className="mt-0.5 text-[color:var(--ink)]">{t.label}</p>
                          </div>
                        </li>
                      ))}
                      {!timelines.length ? (
                        <li className="text-sm text-[color:var(--muted)]">No dates found.</li>
                      ) : null}
                    </ul>
                  </div>
                </div>

                <div className="panel border-amber-400/20 p-6">
                  <h3 className="section-label !text-amber-300/80">Watch-outs</h3>
                  <ul className="mt-4 space-y-2.5">
                    {watchOuts.map((w) => (
                      <li key={w} className="flex gap-3 text-sm">
                        <span className="text-[color:var(--warn)]" aria-hidden="true">
                          !
                        </span>
                        <span>{w}</span>
                      </li>
                    ))}
                    {!watchOuts.length ? (
                      <li className="text-sm text-[color:var(--muted)]">Nothing flagged.</li>
                    ) : null}
                  </ul>
                </div>

                <div className="panel p-6">
                  <h3 className="section-label">Clauses</h3>
                  <div className="mt-4 divide-y divide-[color:var(--line)]">
                    {clauses.slice(0, 8).map((c) => (
                      <details key={c.title} className="group py-3">
                        <summary className="flex cursor-pointer list-none items-center gap-3 text-sm font-medium">
                          <span className="chev text-[color:var(--faint)] transition-transform">›</span>
                          {c.title}
                        </summary>
                        <p className="mt-2 pl-6 text-sm leading-relaxed text-white/80">
                          {c.explanation}
                        </p>
                        {c.excerpt ? (
                          <p className="serif mt-3 ml-6 border-l-2 border-emerald-400/50 pl-3 text-[15px] italic text-[color:var(--muted)]">
                            “{c.excerpt}”
                          </p>
                        ) : null}
                      </details>
                    ))}
                  </div>
                </div>

                <div className="flex justify-center pt-2">
                  <button className="btn-primary" type="button" onClick={() => setTab("ask")}>
                    Ask a question about this document →
                  </button>
                </div>
              </>
            )}
          </section>
        ) : null}

        {tab === "ask" ? (
          <section className="fade-up grid gap-4 lg:grid-cols-[1.5fr_1fr]">
            <div className="panel flex min-h-[28rem] flex-col p-5">
              <div className="flex-1 space-y-3 overflow-auto">
                {!chat.length && !busy ? (
                  <div className="flex h-full flex-col items-center justify-center py-12 text-center">
                    <p className="font-semibold">Ask anything about {title || "your document"}</p>
                    <p className="mt-1 text-sm text-[color:var(--muted)]">
                      Answers come only from the document. If it isn&apos;t there, you&apos;ll be told.
                    </p>
                    {contractId ? (
                      <div className="mt-5 flex flex-wrap justify-center gap-2">
                        {["What's the notice period?", "How much will I be paid?", "Can I terminate early?"].map(
                          (s) => (
                            <button
                              key={s}
                              type="button"
                              className="chip transition hover:border-[color:var(--line-strong)] hover:text-[color:var(--ink)]"
                              onClick={() => setQuestion(s)}
                            >
                              {s}
                            </button>
                          ),
                        )}
                      </div>
                    ) : null}
                  </div>
                ) : null}
                {chat.map((turn, idx) =>
                  turn.role === "user" ? (
                    <div key={`u-${idx}`} className="flex justify-end">
                      <p className="max-w-[85%] rounded-2xl rounded-br-md bg-gradient-to-b from-emerald-400/20 to-emerald-400/10 px-4 py-2.5 text-sm leading-relaxed ring-1 ring-emerald-400/20">
                        {turn.content}
                      </p>
                    </div>
                  ) : (
                    <div
                      key={`a-${idx}`}
                      className="max-w-[92%] rounded-2xl rounded-bl-md border border-[color:var(--line)] bg-white/[0.03] px-4 py-3"
                    >
                      <MarkdownText content={turn.content} />
                    </div>
                  ),
                )}
                {busy && !answer ? (
                  <div className="inline-flex items-center gap-2.5 rounded-2xl border border-[color:var(--line)] bg-white/[0.03] px-4 py-3 text-sm text-[color:var(--muted)]">
                    <span className="flex items-center gap-1" aria-hidden="true">
                      <span className="thinking-dot" />
                      <span className="thinking-dot" />
                      <span className="thinking-dot" />
                    </span>
                    {thinkingStage === "thinking" ? "Thinking…" : "Searching the document…"}
                  </div>
                ) : null}
                {busy && answer ? (
                  <div className="max-w-[92%] rounded-2xl rounded-bl-md border border-emerald-400/20 bg-white/[0.03] px-4 py-3">
                    <MarkdownText content={answer} />
                  </div>
                ) : null}
                {error && !busy ? (
                  <div className="fade-up flex max-w-[92%] items-start gap-3 rounded-2xl rounded-bl-md border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-[color:var(--danger)]">
                    <span aria-hidden="true">⚠</span>
                    <span>{error}</span>
                  </div>
                ) : null}
              </div>
              <div className="mt-4 flex gap-2 rounded-2xl border border-[color:var(--line)] bg-black/40 p-1.5 focus-within:border-emerald-400/50">
                <input
                  className="flex-1 bg-transparent px-3 text-sm outline-none placeholder:text-[color:var(--faint)] disabled:opacity-50"
                  placeholder={contractId ? "Ask about money, notice, parties…" : "Upload a document first"}
                  value={question}
                  disabled={!contractId || busy}
                  onChange={(e) => setQuestion(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") void onAsk();
                  }}
                />
                <button
                  className="btn-primary"
                  type="button"
                  disabled={!contractId || busy || !question.trim()}
                  onClick={() => void onAsk()}
                >
                  Send
                </button>
              </div>
            </div>
            <aside className="panel p-5">
              <h3 className="section-label">Sources</h3>
              <p className="mt-1 text-xs text-[color:var(--muted)]">
                The passages the answer was built from.
              </p>
              <div className="mt-4 space-y-2">
                {citations.map((c) => (
                  <button
                    key={c.chunk_id}
                    type="button"
                    className="w-full rounded-xl border border-[color:var(--line)] bg-white/[0.02] p-3 text-left text-xs transition hover:border-emerald-400/40 hover:bg-white/[0.04]"
                    onClick={() => setAnswer((prev) => prev || c.excerpt)}
                  >
                    <span className="mono flex items-center justify-between text-[10px] text-[color:var(--faint)]">
                      <span>Passage {c.chunk_index}</span>
                      <span>score {c.score}</span>
                    </span>
                    <p className="mt-1.5 line-clamp-4 leading-relaxed text-white/75">{c.excerpt}</p>
                  </button>
                ))}
                {!citations.length ? (
                  <p className="rounded-xl border border-dashed border-[color:var(--line)] p-4 text-center text-xs text-[color:var(--faint)]">
                    Sources appear after you ask.
                  </p>
                ) : null}
              </div>
            </aside>
          </section>
        ) : null}

        <footer className="mt-20 border-t border-[color:var(--line)] py-8 text-center text-xs text-[color:var(--faint)]">
          Informational only, not legal advice. Your PDF is parsed in your browser; only relevant
          excerpts are sent to the selected model.
        </footer>
      </main>
    </div>
  );
}

function Stat({ label, value }: { label: string; value: number }) {
  return (
    <div>
      <p className="text-2xl font-semibold tracking-tight">{value}</p>
      <p className="section-label mt-1">{label}</p>
    </div>
  );
}

function EmptyState({ title, body, action }: { title: string; body: string; action: () => void }) {
  return (
    <div className="panel flex flex-col items-center px-6 py-16 text-center">
      <p className="font-semibold">{title}</p>
      <p className="mt-1.5 max-w-sm text-sm text-[color:var(--muted)]">{body}</p>
      <button className="btn-ghost mt-6" type="button" onClick={action}>
        Go to upload
      </button>
    </div>
  );
}

function LogoMark() {
  return (
    <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-gradient-to-br from-emerald-300 to-cyan-400 text-[13px] font-black text-[color:var(--accent-ink)] shadow-[0_0_20px_-4px_rgba(52,211,153,0.7)]">
      C
    </span>
  );
}

function UploadIcon() {
  return (
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M12 16V4" />
      <path d="m6 10 6-6 6 6" />
      <path d="M4 20h16" />
    </svg>
  );
}

function CheckIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="m5 12 5 5L20 7" />
    </svg>
  );
}

function RefreshIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M21 12a9 9 0 1 1-3-6.7L21 8" />
      <path d="M21 3v5h-5" />
    </svg>
  );
}
