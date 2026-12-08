import fs from "node:fs";
import path from "node:path";
import type { NextConfig } from "next";

function readRootEnvVar(name: string): string {
  const fromProcess = process.env[name]?.trim();
  if (fromProcess !== undefined) return fromProcess;

  const rootEnv = path.resolve(process.cwd(), "..", ".env");
  if (!fs.existsSync(rootEnv)) return "";

  const lines = fs.readFileSync(rootEnv, "utf8").split(/\r?\n/);
  for (const raw of lines) {
    const line = raw.trim();
    if (!line || line.startsWith("#")) continue;
    const eq = line.indexOf("=");
    if (eq === -1) continue;
    const key = line.slice(0, eq).trim();
    if (key !== name) continue;
    return line
      .slice(eq + 1)
      .trim()
      .replace(/^["']|["']$/g, "");
  }
  return "";
}

const nextConfig: NextConfig = {
  reactStrictMode: true,
  env: {
    NEXT_PUBLIC_API_BASE_URL: readRootEnvVar("NEXT_PUBLIC_API_BASE_URL"),
  },
  webpack: (config) => {
    config.resolve.alias = {
      ...config.resolve.alias,
      canvas: false,
    };
    return config;
  },
};

export default nextConfig;
