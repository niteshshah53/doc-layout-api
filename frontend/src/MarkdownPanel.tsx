import { useState } from "react";
import type { Result } from "./api";

export function MarkdownPanel({ result, name }: { result: Result; name: string }) {
  const [copied, setCopied] = useState("");
  const base = name.replace(/\.[^.]+$/, "");

  async function copy() {
    try {
      await navigator.clipboard.writeText(result.markdown);
      setCopied("Copied");
    } catch {
      setCopied("Copying is blocked. Use the download.");
    }
  }

  function downloadJson() {
    const pages = result.pages.map((page) => ({ ...page, image: undefined }));
    const text = JSON.stringify({ page_count: result.page_count, pages }, null, 2);
    download(`${base}.json`, text, "application/json");
  }

  return (
    <div className="markdown">
      <div className="actions">
        <button onClick={copy}>Copy</button>
        <button onClick={() => download(`${base}.md`, result.markdown, "text/markdown")}>
          Download .md
        </button>
        <button onClick={downloadJson}>Download .json</button>
        <span role="status">{copied}</span>
      </div>
      <pre>{result.markdown}</pre>
    </div>
  );
}

function download(name: string, text: string, type: string) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  URL.revokeObjectURL(url);
}
