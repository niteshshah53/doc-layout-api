import { useMemo, useState } from "react";
import type { Result } from "./api";
import { MarkdownPanel } from "./MarkdownPanel";
import { PageView } from "./PageView";
import { COLOURS, GROUPS, type Group, groupOf } from "./regions";

const ZOOM = { min: 50, max: 200, step: 25 };

export function ResultView({ result, name }: { result: Result; name: string }) {
  const [pageIndex, setPageIndex] = useState(0);
  const [selected, setSelected] = useState<number | null>(null);
  const [hidden, setHidden] = useState<Set<Group>>(new Set());
  const [showOrder, setShowOrder] = useState(true);
  const [zoom, setZoom] = useState(75);
  const [tab, setTab] = useState<"regions" | "markdown">("regions");

  const page = result.pages[pageIndex]!;
  const counts = useMemo(() => {
    const found = new Map<Group, number>();
    for (const { label } of page.blocks) {
      found.set(groupOf(label), (found.get(groupOf(label)) ?? 0) + 1);
    }
    return found;
  }, [page]);

  function toggle(group: Group) {
    const next = new Set(hidden);
    if (!next.delete(group)) next.add(group);
    setHidden(next);
  }

  function openPage(index: number) {
    setPageIndex(index);
    setSelected(null);
  }

  return (
    <main className="result">
      <nav className="pages" aria-label="Pages">
        {result.pages.map((item, index) => (
          <button
            key={item.number}
            aria-current={index === pageIndex ? "page" : undefined}
            onClick={() => openPage(index)}
          >
            <img src={item.image} alt="" />
            Page {item.number}
          </button>
        ))}
        {result.page_count > result.pages.length && (
          <p>
            The first {result.pages.length} of {result.page_count} pages were analysed.
          </p>
        )}
      </nav>

      <section className="desk" aria-label="Page view">
        <div className="toolbar">
          {GROUPS.filter((group) => counts.has(group)).map((group) => (
            <button
              key={group}
              className="filter"
              aria-pressed={!hidden.has(group)}
              onClick={() => toggle(group)}
            >
              <i style={{ background: COLOURS[group] }} />
              {group} {counts.get(group)}
            </button>
          ))}
          <span className="space" />
          <label>
            <input
              type="checkbox"
              checked={showOrder}
              onChange={(event) => setShowOrder(event.target.checked)}
            />
            Reading order
          </label>
          <button
            aria-label="Smaller"
            disabled={zoom <= ZOOM.min}
            onClick={() => setZoom(zoom - ZOOM.step)}
          >
            −
          </button>
          <output>{zoom}%</output>
          <button
            aria-label="Larger"
            disabled={zoom >= ZOOM.max}
            onClick={() => setZoom(zoom + ZOOM.step)}
          >
            +
          </button>
        </div>
        <div className="canvas">
          <div style={{ width: `${zoom}%` }}>
            <PageView
              page={page}
              hidden={hidden}
              showOrder={showOrder}
              selected={selected}
              onSelect={(index) => {
                setSelected(index);
                setTab("regions");
              }}
            />
          </div>
        </div>
      </section>

      <aside key={page.number}>
        <div className="tabs">
          <button aria-pressed={tab === "regions"} onClick={() => setTab("regions")}>
            Regions
          </button>
          <button aria-pressed={tab === "markdown"} onClick={() => setTab("markdown")}>
            Markdown
          </button>
        </div>
        {tab === "markdown" ? (
          <MarkdownPanel result={result} name={name} />
        ) : (
          <>
            <p className="summary">
              {page.blocks.length} regions on page {page.number}, found in{" "}
              {Math.round(page.detection_ms)} ms.
              {!page.has_text && " This page is a picture, so there is no text to copy."}
            </p>
            <ol className="regions">
              {page.blocks.map((block, index) => {
                const group = groupOf(block.label);
                if (hidden.has(group)) return null;
                return (
                  <li key={index} value={index + 1}>
                    <button
                      aria-pressed={index === selected}
                      ref={(element) => {
                        if (index === selected) {
                          element?.scrollIntoView?.({ block: "nearest" });
                        }
                      }}
                      onClick={() => setSelected(index === selected ? null : index)}
                    >
                      <b style={{ background: COLOURS[group] }}>{index + 1}</b>
                      <span>
                        <strong>{block.label}</strong>
                        <small>{Math.round(block.score * 100)}% sure</small>
                        {block.text && <q>{block.text}</q>}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ol>
          </>
        )}
      </aside>
    </main>
  );
}
