export interface Block {
  label: string;
  score: number;
  box: { x1: number; y1: number; x2: number; y2: number };
  text: string | null;
}

export interface Page {
  number: number;
  width: number;
  height: number;
  has_text: boolean;
  detection_ms: number;
  image: string;
  blocks: Block[]; // in reading order
}

export interface Result {
  page_count: number;
  pages: Page[];
  markdown: string;
}

export interface Limits {
  max_file_mb: number;
  max_pages: number;
}

export async function getLimits(): Promise<Limits> {
  const response = await fetch("/api/v1/health");
  if (!response.ok) throw new Error("The server does not answer.");
  return (await response.json()) as Limits;
}

export async function analyze(file: File, signal: AbortSignal): Promise<Result> {
  const body = new FormData();
  body.append("file", file);
  let response: Response;
  try {
    response = await fetch("/api/v1/analyze", { method: "POST", body, signal });
  } catch (error) {
    if (signal.aborted) throw error;
    throw new Error("The server does not answer. Check that it is running.", {
      cause: error,
    });
  }
  const answer: unknown = await response.json().catch(() => null);
  if (!response.ok) throw new Error(readProblem(answer, response.status));
  return answer as Result;
}

/** The server explains each problem in the field "detail". */
function readProblem(answer: unknown, status: number): string {
  if (typeof answer === "object" && answer !== null && "detail" in answer) {
    if (typeof answer.detail === "string") return answer.detail;
  }
  return `The analysis failed (error ${status}).`;
}
