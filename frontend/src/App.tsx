import { useEffect, useRef, useState } from "react";
import { type Limits, type Result, analyze, getLimits } from "./api";
import { ResultView } from "./ResultView";
import { StartView } from "./StartView";

export default function App() {
  const [limits, setLimits] = useState<Limits | null>(null);
  const [name, setName] = useState("");
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState("");
  const running = useRef<AbortController | null>(null);

  useEffect(() => {
    getLimits().then(setLimits, () => setError("The server does not answer yet."));
    return () => running.current?.abort();
  }, []);

  async function open(file: File) {
    if (limits && file.size > limits.max_file_mb * 1024 * 1024) {
      setError(`The file is larger than ${limits.max_file_mb} MB.`);
      return;
    }
    // Only the newest file counts: an old, slow answer must not replace it.
    running.current?.abort();
    const request = new AbortController();
    running.current = request;
    setError("");
    setName(file.name);
    try {
      const answer = await analyze(file, request.signal);
      if (!request.signal.aborted) setResult(answer);
    } catch (problem) {
      if (request.signal.aborted) return;
      setName("");
      setError(problem instanceof Error ? problem.message : "The analysis failed.");
    }
  }

  async function openSample() {
    try {
      const response = await fetch("/sample.pdf");
      if (!response.ok) throw new Error();
      await open(new File([await response.blob()], "sample.pdf"));
    } catch {
      setError("The sample could not be loaded.");
    }
  }

  function close() {
    running.current?.abort();
    setResult(null);
    setName("");
    setError("");
  }

  return (
    <>
      <header>
        <strong>Layout Vision</strong>
        {name && <span className="file">{name}</span>}
        {name && <button onClick={close}>{result ? "Open another file" : "Cancel"}</button>}
      </header>
      {result ? (
        <ResultView result={result} name={name} />
      ) : name ? (
        <main className="working" role="status">
          <div className="scan" aria-hidden="true" />
          Reading the pages of {name}
        </main>
      ) : (
        <StartView limits={limits} error={error} onFile={open} onSample={openSample} />
      )}
    </>
  );
}
