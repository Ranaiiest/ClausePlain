export const API_BASE = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "").trim().replace(/\/$/, "");

export const LIMITS = {
  maxFileMb: 10,
  maxPages: 40,
  maxWords: 25000,
  batchPages: 10,
} as const;

export const GROQ_MODELS = [
  "openai/gpt-oss-20b",
  "openai/gpt-oss-120b",
] as const;
