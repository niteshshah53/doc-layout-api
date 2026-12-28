import { type DragEvent, useRef, useState } from "react";
import type { Limits } from "./api";

interface Props {
  limits: Limits | null;
  error: string;
  onFile: (file: File) => void;
  onSample: () => void;
}

export function StartView({ limits, error, onFile, onSample }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  function drop(event: DragEvent) {
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer.files[0];
    if (file) onFile(file);
  }

  return (
    <main className="start">
      <div className="intro">
        <h1>Drop in a document and see how each page is built</h1>
        <p>
          Layout Vision marks headings, text, tables and pictures, puts them in
          reading order and writes the text of a PDF as Markdown.
        </p>
        <div
          className={dragging ? "drop dragging" : "drop"}
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={drop}
        >
          <input
            ref={input}
            type="file"
            aria-label="Document"
            accept=".pdf,image/png,image/jpeg,image/tiff,image/bmp,image/webp"
            hidden
            onChange={(event) => {
              const file = event.target.files?.[0];
              if (file) onFile(file);
              event.target.value = ""; // the same file can be chosen again
            }}
          />
          <button className="primary" onClick={() => input.current?.click()}>
            Choose a file
          </button>
          <button onClick={onSample}>Open the sample report</button>
          <p>
            Or drop a file here: PDF, PNG, JPEG, TIFF, BMP or WebP
            {limits && `, up to ${limits.max_file_mb} MB and ${limits.max_pages} pages`}
          </p>
        </div>
        {error && (
          <p className="problem" role="alert">
            {error}
          </p>
        )}
      </div>
      <img
        className="example"
        src="/example.webp"
        alt="A report page. Its title, table and paragraphs are marked and numbered."
      />
    </main>
  );
}
