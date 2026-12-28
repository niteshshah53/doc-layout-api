import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import App from "./App";

const box = { x1: 10, y1: 20, x2: 110, y2: 60 };
const page = (number: number, title: string) => ({
  number,
  width: 200,
  height: 300,
  has_text: true,
  detection_ms: 123.4,
  image: "data:image/webp;base64,AA==",
  blocks: [
    { label: "Title", score: 0.97, box, text: title },
    { label: "Table", score: 0.91, box, text: "a 1" },
  ],
});
const result = {
  page_count: 5,
  pages: [page(1, "Annual report"), page(2, "Second page")],
  markdown: "# Annual report\n",
};
const limits = { max_file_mb: 1, max_pages: 2 };

type Answer = () => Promise<Response>;
let answers: Answer[];
const json = (body: unknown, status = 200) => () =>
  Promise.resolve(new Response(JSON.stringify(body), { status }));

beforeEach(() => {
  answers = [];
  vi.stubGlobal("fetch", (url: string) => {
    if (url === "/api/v1/health") return json(limits)();
    return answers.shift()!();
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

async function choose(name = "report.pdf", size = 10) {
  await screen.findByText(/up to 1 MB and 2 pages/);
  const file = new File(["x".repeat(size)], name);
  await userEvent.upload(screen.getByLabelText("Document"), file, {
    applyAccept: false,
  });
}

test("shows the regions in reading order and draws them with page coordinates", async () => {
  answers = [json(result)];
  const { container } = render(<App />);
  await choose();
  expect(await screen.findByText("Annual report")).toBeTruthy();
  expect(screen.getByText(/first 2 of 5 pages/)).toBeTruthy();
  const svg = container.querySelector("svg.page")!;
  expect(svg.getAttribute("viewBox")).toBe("0 0 200 300");
  const rect = svg.querySelector("rect")!;
  expect([rect.getAttribute("x"), rect.getAttribute("width")]).toEqual(["10", "100"]);
});

test("hides a group, changes the page and shows the Markdown", async () => {
  answers = [json(result)];
  render(<App />);
  await choose();
  await userEvent.click(await screen.findByRole("button", { name: "Tables 1" }));
  const list = screen.getByRole("list");
  expect(within(list).queryByText("Table")).toBeNull();
  expect(within(list).getByText("Title")).toBeTruthy();
  await userEvent.click(screen.getByRole("button", { name: "Page 2" }));
  expect(screen.getByText("Second page")).toBeTruthy();
  await userEvent.click(screen.getByRole("button", { name: "Markdown" }));
  expect(screen.getByText("# Annual report")).toBeTruthy();
});

test("shows the reason from the server, and the next try works", async () => {
  answers = [json({ detail: "The PDF is protected with a password." }, 422), json(result)];
  render(<App />);
  await choose();
  const alert = await screen.findByRole("alert");
  expect(alert.textContent).toBe("The PDF is protected with a password.");
  await choose();
  expect(await screen.findByText("Annual report")).toBeTruthy();
});

test("refuses a file that is too large without sending it", async () => {
  render(<App />);
  await choose("big.pdf", 1024 * 1024 + 1);
  expect((await screen.findByRole("alert")).textContent).toContain("1 MB");
});

test("an answer that comes after Cancel is ignored", async () => {
  let finish!: (response: Response) => void;
  answers = [() => new Promise((resolve) => (finish = resolve))];
  render(<App />);
  await choose();
  await userEvent.click(await screen.findByRole("button", { name: "Cancel" }));
  finish(new Response(JSON.stringify(result)));
  await waitFor(() => expect(screen.getByText("Choose a file")).toBeTruthy());
  await new Promise((resolve) => setTimeout(resolve, 20));
  expect(screen.queryByText("Annual report")).toBeNull();
});
