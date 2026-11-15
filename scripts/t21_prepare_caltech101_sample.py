"""Prepare a local-only, diverse Caltech-101 sample for T21 runtime tests."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATASET = "bitmind/caltech-101"
SPLIT = "train"
API = "https://datasets-server.huggingface.co/rows"
CALTECH_PAGE = "https://data.caltech.edu/records/mzrjq-6wc02"
VIEWER_PAGE = "https://huggingface.co/datasets/bitmind/caltech-101"
UPSTREAM_CARD = "https://huggingface.co/datasets/HuggingFaceM4/Caltech-101"
LICENSE_NOTE = (
    "CC BY 4.0 is declared by the HuggingFaceM4 Caltech-101 loader/card. "
    "The CaltechDATA record's retrieved Rights field does not show a populated license value; "
    "keep this sample local and do not redistribute until original image rights are independently confirmed."
)


def fetch_json(url: str, retries: int = 4) -> dict:
    request = Request(url, headers={"User-Agent": "codesign-hw-t21-benchmark/1.0"})
    last_error = None
    for attempt in range(retries):
        try:
            with urlopen(request, timeout=45) as response:
                return json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(1.0 + attempt * 1.5)
    raise RuntimeError(f"dataset viewer request failed after {retries} attempts: {last_error}")


def safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")
    if not value:
        raise ValueError("empty safe filename")
    return value[:80]


def download_bytes(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "codesign-hw-t21-benchmark/1.0"})
    with urlopen(request, timeout=60) as response:
        if response.status != 200:
            raise RuntimeError(f"image download returned HTTP {response.status}")
        data = response.read()
    if not data:
        raise RuntimeError("downloaded image is empty")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "data" / "external" / "caltech101_sample")
    args = parser.parse_args()
    if not 2 <= args.count <= 101 or not 0 <= args.seed < 2**64:
        parser.error("count must be 2..101 and seed must be an unsigned 64-bit integer")

    first_query = urlencode({
        "dataset": DATASET, "config": "default", "split": SPLIT,
        "offset": 0, "length": 100,
    })
    first_page = fetch_json(API + "?" + first_query)
    total = int(first_page["num_rows_total"])
    if total < 100:
        raise RuntimeError(f"unexpected Caltech-101 row count: {total}")
    offsets = sorted(set([0] + list(range(400, total, 400))))
    candidates: dict[str, list[dict]] = defaultdict(list)
    pages = [first_page]
    for offset in offsets[1:]:
        query = urlencode({
            "dataset": DATASET, "config": "default", "split": SPLIT,
            "offset": offset, "length": 100,
        })
        pages.append(fetch_json(API + "?" + query))
        time.sleep(0.25)

    for page in pages:
        for item in page["rows"]:
            row = item["row"]
            filename = str(row["filename"])
            if "/" not in filename:
                continue
            label, image_name = filename.split("/", 1)
            if label.lower() in {"background_google", "background-google"}:
                continue
            if not row.get("image", {}).get("src"):
                continue
            candidates[label].append({
                "filename": filename,
                "image_name": image_name,
                "image": row["image"],
                "row_idx": item.get("row_idx"),
            })

    available = sorted(candidates)
    if len(available) < args.count:
        raise RuntimeError(
            f"only {len(available)} object categories sampled from viewer pages; "
            f"need {args.count}; add more page offsets"
        )
    rng = random.Random(args.seed)
    selected_labels = sorted(rng.sample(available, args.count))
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    images_dir = output / "images"
    images_dir.mkdir(exist_ok=True)

    records = []
    for index, label in enumerate(selected_labels, start=1):
        row = rng.choice(candidates[label])
        payload = download_bytes(row["image"]["src"])
        filename = f"{index:02d}_{safe_name(label)}_{safe_name(row['image_name'])}"
        target = images_dir / filename
        target.write_bytes(payload)
        with Image.open(target) as image:
            image.verify()
        with Image.open(target) as image:
            width, height = image.size
            image_format = image.format
        if image_format not in ("JPEG", "PNG", "WEBP"):
            target.unlink(missing_ok=True)
            raise ValueError(f"unsupported image format for {row['filename']}: {image_format}")
        if width != int(row["image"]["width"]) or height != int(row["image"]["height"]):
            raise ValueError(f"viewer/image dimension mismatch: {row['filename']}")
        records.append({
            "input_ref": target.relative_to(ROOT).as_posix(),
            "filename": filename,
            "source_filename": row["filename"],
            "row_idx": row["row_idx"],
            "label_name": label,
            "split": SPLIT,
            "width": width,
            "height": height,
            "format": image_format,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "source_dataset": DATASET,
        })
        print(f"[{index}/{args.count}] {row['filename']} {width}x{height}", flush=True)

    manifest = {
        "dataset": DATASET,
        "split": SPLIT,
        "sample_method": "one deterministic image per object category from evenly spaced 100-row pages",
        "source_rows_total": total,
        "viewer_page_offsets": offsets,
        "seed": args.seed,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "count": len(records),
        "license": "CC BY 4.0 (declared by HuggingFaceM4 source loader; rights caveat applies)",
        "license_status_note": LICENSE_NOTE,
        "caltechdata_record": CALTECH_PAGE,
        "dataset_viewer": VIEWER_PAGE,
        "upstream_dataset_card": UPSTREAM_CARD,
        "citation": (
            "Li, F.-F., Andreeto, M., Ranzato, M., & Perona, P. (2022). "
            "Caltech 101 (1.0) [Data set]. CaltechDATA. https://doi.org/10.22002/D1.20086"
        ),
        "redistribution_status": "local-only benchmark sample; do not redistribute until rights are independently confirmed",
        "images": records,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    readme = f"""# Caltech-101 — local T21 benchmark sample

This folder contains {len(records)} images from {len(records)} distinct object categories
in the {DATASET} viewer's {SPLIT} split. It is for local performance testing only,
not model accuracy claims.

- CaltechDATA source record: {CALTECH_PAGE}
- Dataset viewer: {VIEWER_PAGE}
- Upstream source card/loader declaring CC BY 4.0: {UPSTREAM_CARD}
- License caveat: {LICENSE_NOTE}
- Citation: {manifest['citation']}

The exact selected images, labels, dimensions, source filenames and SHA-256 checksums
are in manifest.json. Do not redistribute this local sample until rights are confirmed.
"""
    (output / "DATASET_CARD.md").write_text(readme, encoding="utf-8")
    print(f"Downloaded {len(records)} images across {len(selected_labels)} categories to {output}", flush=True)
    print(f"Total bytes: {sum(x['bytes'] for x in records)}", flush=True)
    print(f"Dimensions: width {min(x['width'] for x in records)}-{max(x['width'] for x in records)}, "
          f"height {min(x['height'] for x in records)}-{max(x['height'] for x in records)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
