"""Check a running service with the real model.

python scripts/smoke_test.py http://localhost:8000
"""

import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

SAMPLE = Path(__file__).parents[1] / "frontend/public/sample.pdf"


def wait_until_ready(url: str) -> None:
    for _ in range(60):
        try:
            with urllib.request.urlopen(f"{url}/api/v1/health", timeout=2):
                return
        except OSError:
            time.sleep(1)
    raise SystemExit("The service did not start")


def upload(url: str, data: bytes) -> dict:
    boundary = uuid.uuid4().hex
    body = (
        (
            f"--{boundary}\r\nContent-Disposition: form-data; "
            'name="file"; filename="a.pdf"\r\n\r\n'
        ).encode()
        + data
        + f"\r\n--{boundary}--\r\n".encode()
    )
    request = urllib.request.Request(
        f"{url}/api/v1/analyze?images=false",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def main(url: str) -> None:
    wait_until_ready(url)
    result = upload(url, SAMPLE.read_bytes())
    labels = {block["label"] for page in result["pages"] for block in page["blocks"]}
    assert result["page_count"] == 3
    assert {"Section-header", "Text", "Table", "Picture", "Caption"} <= labels, labels
    assert "TDRS-K Atlas V CCAFS 1/30/13 NASA" in result["markdown"]

    try:
        upload(url, b"not a document")
    except urllib.error.HTTPError as error:
        assert error.code == 415, error.code
    else:
        raise SystemExit("A wrong file was accepted")

    with urllib.request.urlopen(url) as page:
        assert b"Layout Vision" in page.read()
    print("The service works:", ", ".join(sorted(labels)))


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/"))
