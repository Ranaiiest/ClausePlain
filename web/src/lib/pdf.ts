import { LIMITS } from "./config";

export type ParsedPdf = {
  title: string;
  pages: string[];
  wordCount: number;
  pageCount: number;
};

function countWords(text: string): number {
  return text.trim() ? text.trim().split(/\s+/).length : 0;
}

export async function parsePdfFile(file: File): Promise<ParsedPdf> {
  if (file.size > LIMITS.maxFileMb * 1024 * 1024) {
    throw new Error(`File exceeds ${LIMITS.maxFileMb} MB limit.`);
  }

  const pdfjs = await import("pdfjs-dist/legacy/build/pdf.mjs");
  pdfjs.GlobalWorkerOptions.workerSrc = new URL(
    "pdfjs-dist/legacy/build/pdf.worker.min.mjs",
    import.meta.url,
  ).toString();

  const data = new Uint8Array(await file.arrayBuffer());
  const doc = await pdfjs.getDocument({ data }).promise;
  if (doc.numPages > LIMITS.maxPages) {
    throw new Error(`PDF has ${doc.numPages} pages; max is ${LIMITS.maxPages}.`);
  }

  const pages: string[] = [];
  for (let i = 1; i <= doc.numPages; i += 1) {
    const page = await doc.getPage(i);
    const content = await page.getTextContent();
    const strings = content.items
      .map((item) => ("str" in item ? String((item as { str: string }).str) : ""))
      .filter(Boolean);
    pages.push(strings.join(" "));
  }

  const wordCount = countWords(pages.join(" "));
  if (wordCount > LIMITS.maxWords) {
    throw new Error(`Document has ${wordCount} words; max is ${LIMITS.maxWords}.`);
  }
  if (wordCount < 40) {
    throw new Error("Too little extractable text. Scanned PDFs need OCR.");
  }

  const title = file.name.replace(/\.[^.]+$/, "") || "document";
  return { title, pages, wordCount, pageCount: pages.length };
}

export async function parseTextFile(file: File): Promise<ParsedPdf> {
  if (file.size > LIMITS.maxFileMb * 1024 * 1024) {
    throw new Error(`File exceeds ${LIMITS.maxFileMb} MB limit.`);
  }
  const text = await file.text();
  const wordCount = countWords(text);
  if (wordCount > LIMITS.maxWords) {
    throw new Error(`Document has ${wordCount} words; max is ${LIMITS.maxWords}.`);
  }
  if (wordCount < 40) {
    throw new Error("File is too short to analyze.");
  }
  const words = text.trim().split(/\s+/);
  const pages: string[] = [];
  for (let i = 0; i < words.length; i += 400) {
    pages.push(words.slice(i, i + 400).join(" "));
  }
  if (pages.length > LIMITS.maxPages) {
    throw new Error(`Text splits into ${pages.length} pages; max is ${LIMITS.maxPages}.`);
  }
  return {
    title: file.name.replace(/\.[^.]+$/, "") || "document",
    pages,
    wordCount,
    pageCount: pages.length,
  };
}
