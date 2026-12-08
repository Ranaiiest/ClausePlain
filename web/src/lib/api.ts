import { API_BASE, LIMITS } from "./config";

export type ProviderStatus = {
  ollama_online: boolean;
  ollama_models: string[];
  groq_ready: boolean;
  groq_models: string[];
  default_provider: string;
};

export type Citation = {
  chunk_id: string;
  chunk_index: number;
  score: number;
  excerpt: string;
};

async function jsonFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || JSON.stringify(body);
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export function fetchProviders(): Promise<ProviderStatus> {
  return jsonFetch("/v1/providers");
}

export async function ingestBatches(args: {
  tenantId: string;
  title: string;
  pages: string[];
  provider: string;
  model: string;
  onProgress: (msg: string, pct: number) => void;
}): Promise<string> {
  const { pages, title, tenantId, provider, model, onProgress } = args;
  const total = pages.length;
  let contractId: string | undefined;
  for (let start = 0; start < total; start += LIMITS.batchPages) {
    const end = Math.min(start + LIMITS.batchPages, total);
    const batch = pages.slice(start, end);
    onProgress(
      `Indexing pages ${start + 1}–${end} of ${total}…`,
      Math.round((end / total) * 100),
    );
    const body = await jsonFetch<{ contract_id: string }>("/v1/documents/ingest-batch", {
      method: "POST",
      body: JSON.stringify({
        tenant_id: tenantId,
        contract_id: contractId,
        title,
        pages: batch,
        page_start: start + 1,
        page_end: end,
        total_pages: total,
        is_final: end >= total,
        provider,
        model,
      }),
    });
    contractId = body.contract_id;
  }
  if (!contractId) throw new Error("Ingest produced no contract_id");
  return contractId;
}

export function analyzeDocument(args: {
  tenantId: string;
  contractId: string;
  title: string;
  provider: string;
  model: string;
}) {
  return jsonFetch<{
    analysis: Record<string, unknown>;
    latency_seconds: number;
    model_name: string;
    verification?: unknown;
  }>("/v1/documents/analyze", {
    method: "POST",
    body: JSON.stringify({
      tenant_id: args.tenantId,
      contract_id: args.contractId,
      title: args.title,
      provider: args.provider,
      model: args.model,
    }),
  });
}

export async function askStream(args: {
  tenantId: string;
  contractId: string;
  title: string;
  question: string;
  provider: string;
  model: string;
  history: { role: string; content: string }[];
  onStatus?: (stage: string) => void;
  onCitations: (c: Citation[]) => void;
  onToken: (t: string) => void;
  onReplace?: (t: string) => void;
}): Promise<string> {
  const res = await fetch(`${API_BASE}/v1/documents/ask/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      tenant_id: args.tenantId,
      contract_id: args.contractId,
      title: args.title,
      question: args.question,
      provider: args.provider,
      model: args.model,
      history: args.history,
    }),
  });
  if (!res.ok || !res.body) {
    throw new Error(
      res.status === 404
        ? "This document is no longer on the server (it expired or the server restarted). Upload it again to keep asking."
        : `Ask failed: ${res.status}`,
    );
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let answer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() || "";
    for (const part of parts) {
      const line = part
        .split("\n")
        .map((l) => l.trim())
        .find((l) => l.startsWith("data:"));
      if (!line) continue;
      const payload = JSON.parse(line.slice(5).trim());
      if (payload.type === "status") args.onStatus?.(payload.stage || "thinking");
      if (payload.type === "citations") args.onCitations(payload.citations || []);
      if (payload.type === "token") {
        answer += payload.text || "";
        args.onToken(payload.text || "");
      }
      if (payload.type === "replace") {
        answer = payload.text || "";
        args.onReplace?.(answer);
      }
      if (payload.type === "done" && payload.answer) answer = payload.answer;
      if (payload.type === "error") throw new Error(payload.detail || "stream error");
    }
  }
  return answer;
}

export async function deleteDocument(args: {
  tenantId: string;
  contractId: string;
}): Promise<void> {
  const qs = new URLSearchParams({ tenant_id: args.tenantId }).toString();
  await fetch(`${API_BASE}/v1/documents/${encodeURIComponent(args.contractId)}?${qs}`, {
    method: "DELETE",
  });
}
