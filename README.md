# Layout Vision

[![CI](https://github.com/niteshshah53/doc-layout-api/actions/workflows/ci.yml/badge.svg)](https://github.com/niteshshah53/doc-layout-api/actions/workflows/ci.yml)

Layout Vision finds the parts of a document page, for example headings, text, tables and pictures. It puts them in the order in which a person reads them and writes the text of a PDF as Markdown. That is the first step before a search index or a chatbot can work with a document.

![Demo: a report is opened, the parts of each page are marked and numbered, and the text appears as Markdown](docs/demo.gif)

The model is ready-made: [Docling Heron](https://huggingface.co/docling-project/docling-layout-heron) (RT-DETR v2). I did not train it. This project is about everything around it: file handling, reading order, measuring, API, web page and packaging.

## What it does

| Step | Tools |
| --- | --- |
| Open PDF, PNG, JPEG, TIFF, BMP and WebP files safely | pypdfium2, Pillow |
| Find 17 kinds of regions on each page | ONNX Runtime |
| Remove double boxes, sort in reading order, write Markdown | Python, NumPy |
| Answer requests, describe the API | FastAPI, Pydantic |
| Show regions, reading order and text | React, TypeScript, Vite |
| Compare models on 2,499 pages with human labels | pycocotools, PyArrow |
| Test, build and scan on each change | pytest, Vitest, GitHub Actions, Trivy |

```text
PDF or image -> page pictures -> model -> remove doubles -> reading order -> JSON, Markdown
      |                                                           ^
      +---------------- text with positions (PDF only) -----------+
```

## Results

Measured on 2,499 pages (32,326 labelled regions) from the test part of [DocLayNet](https://huggingface.co/datasets/docling-project/DocLayNet-v1.1): manuals, laws, patents, tenders and financial reports.

| Model | mAP | Regions found | Correct boxes | Time per page | File |
| --- | --- | --- | --- | --- | --- |
| Heron (used here) | 0.598 | 87.1% | 77.5% | 307 ms | 172 MB |
| Egret-medium | 0.569 | 85.7% | 77.0% | 119 ms | 79 MB |

*mAP* also checks how exact the boxes are. *Regions found* and *correct boxes* describe what a user sees: label correct, at least half overlap, score of at least 0.5. The time is the median on a laptop CPU (Intel i9-14900HX).

**Which model?** Egret-medium is 2.6 times faster and finds 1.4 percentage points fewer regions. I use Heron because a missing region means missing text. For many thousands of pages I would choose Egret-medium. Changing it only needs a setting.

**Strong and weak classes (Heron, AP):** text 0.80, pictures 0.79 and lists 0.75 are found well. Titles have only 0.04: the model finds most of them, but calls about half of them "Section-header".

**Why is the mAP lower than in the [paper](https://arxiv.org/abs/2509.11720) (0.699)?** The authors count several guesses per box and all test pages. I count one label per box, as the service returns it, and half of the test pages. On 209 pages, the original PyTorch model with one label per box reaches 0.613 and this service 0.614. So the conversion to ONNX costs no accuracy.

All numbers are in [docs/benchmark.json](docs/benchmark.json).

## Problems I found and solved

The first version worked on clean images. Then I tested it with files that people really upload:

| Test | First version | Now |
| --- | --- | --- |
| Phone photo, taken sideways | 15 boxes in wrong places | same 11 regions as the straight page |
| PNG with a transparent background | 0 regions | 11 regions |
| Damaged JPEG | server error (500) | clear message (422) |
| Image with 400 megapixels | server error (500) | clear message (422) |
| Health check while 8 pages are analysed | 1.6 s | 9 ms |
| Page with two columns | jumps between the columns | left column first, then the right one |
| Docker image | 2.2 GB, downloads the model at the start | 0.75 GB, contains the model |

- **The server stood still during an analysis.** The model ran directly in an `async` function, so nobody else got an answer. Now it runs in a second thread.
- **Pages were resized twice.** First to 1,024 and then to 640 pixels. Now there is one step, and the text comes from the PDF and not from the small picture.
- **The export looked wrong, but the test was wrong.** ONNX and PyTorch gave different boxes. The reason: exporting changes the PyTorch model in memory. Now the script calculates the PyTorch answer first, and the largest difference is 0.000005.

## Try it

```bash
docker compose up --build
```

Then open http://localhost:8000. The first build takes several minutes because it converts the model. The API documentation is at http://localhost:8000/docs.

```bash
curl -F "file=@frontend/public/sample.pdf" "http://localhost:8000/api/v1/analyze?images=false"
```

```jsonc
{
  "page_count": 3,
  "pages": [
    ...
    {
      "number": 2,
      "width": 1275,
      "height": 1651,
      "has_text": true,
      "detection_ms": 339.3,
      "blocks": [
        ...
        {
          "label": "Section-header",
          "score": 0.8688,
          "box": {"x1": 124.8, "y1": 256.9, "x2": 406.0, "y2": 277.3},
          "text": "5. Launch Operations Support"
        },
        ...
      ]
    },
    ...
  ],
  "markdown": "## Range Flight Safety Systems\n\n..."
}
```

(Part of the answer for the [sample report](frontend/public/sample.pdf).)

**For development** you need [uv](https://docs.astral.sh/uv/) and Node.js 24:

```bash
uv sync
uv run --group export python scripts/export_model.py   # creates models/heron.onnx
uv run uvicorn app.main:app                            # API on port 8000
npm --prefix frontend ci
npm --prefix frontend run dev                          # web page with live reload

uv run pytest                                          # 44 tests
npm --prefix frontend test
```

**Repeat the benchmark:** save [this file](https://huggingface.co/datasets/docling-project/DocLayNet-v1.1/resolve/main/data/test-00001-of-00002-b2396409212624ed.parquet) (885 MB) as `data/benchmark/raw/doclaynet-test-00001.parquet`, then follow the first lines of [scripts/benchmark.py](scripts/benchmark.py).

**Settings** are environment variables, for example `LAYOUT_MIN_SCORE=0.6` or `LAYOUT_WEIGHTS=models/egret-medium.onnx`. All of them are in [app/config.py](app/config.py).

## Where is what?

| File | Content |
| --- | --- |
| [app/documents.py](app/documents.py) | opens files, limits their size, reads the text of a PDF |
| [app/detector.py](app/detector.py) | runs the model |
| [app/layout.py](app/layout.py) | removes double boxes, finds the reading order |
| [app/analyzer.py](app/analyzer.py) | connects these steps, one document at a time |
| [frontend/src](frontend/src) | web page |
| [scripts](scripts) | model export, benchmark, smoke test |

## Limits

- **No text recognition (OCR).** Photos and scans get boxes and a reading order, but no text. If a scan already contains text, its quality depends on the program that added it.
- **Tables are found, not rebuilt.** Their text is there, but not the rows and columns.
- **The reading order has no score.** The dataset has no labels for it. I checked it by eye and with tests for typical pages. Notes in the margin and forms can be in the wrong place.
- **The benchmark is not completely independent.** Pages from DocLayNet were also used to train the model. The paper does not say if the test pages were left out.
- **One document at a time.** Other requests wait up to 20 seconds and then get "busy" (503). There are no user accounts, so do not put it on the open internet as it is.

## License

The code has the [MIT license](LICENSE), the models have the Apache 2.0 license. The sample report uses public pages from two NASA reports. The font Atkinson Hyperlegible Next has the SIL Open Font License.
