"""Download a small, attributed, diverse test subset from Oxford-IIIT Pet."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATASET = "timm/oxford-iiit-pet"
SPLIT = "test"
API = "https://datasets-server.huggingface.co/rows"
OFFICIAL_PAGE = "https://www.robots.ox.ac.uk/~vgg/data/pets/"
DATASET_CARD = "https://huggingface.co/datasets/timm/oxford-iiit-pet"
LICENSE = "CC BY-SA 4.0"


def fetch_json(url: str) -> dict:
    request = Request(url, headers={"User-Agent": "codesign-hw-t20-benchmark/1.0"})
    with urlopen(request, timeout=45) as response:
        return json.loads(response.read().decode("utf-8"))


def safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")
    if not value:
        raise ValueError("empty safe filename")
    return value[:80]


def download_bytes(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "codesign-hw-t20-benchmark/1.0"})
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
    parser.add_argument("--seed", type=int, default=20261113)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "data" / "external" / "oxford_iiit_pet_sample")
    args = parser.parse_args()
    if not 2 <= args.count <= 37 or not 0 <= args.seed < 2**64:
        parser.error("count must be 2..37 and seed must be an unsigned 64-bit integer")

    query = urlencode({
        "dataset": DATASET, "config": "default", "split": SPLIT,
        "offset": 0, "length": 100,
    })
    page = fetch_json(API + "?" + query)
    names = page["features"][1]["type"]["names"]
    rows = [item["row"] for item in page["rows"]]
    by_label: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        label = int(row["label"])
        if not 0 <= label < len(names):
            raise ValueError(f"unexpected class label: {label}")
        by_label[label].append(row)

    available = sorted(by_label)
    if len(available) < args.count:
        raise RuntimeError(
            f"only {len(available)} distinct labels in first 100 rows; "
            "increase row sampling before downloading"
        )
    rng = random.Random(args.seed)
    selected_labels = sorted(rng.sample(available, args.count))
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    images_dir = output / "images"
    images_dir.mkdir(exist_ok=True)

    records = []
    for index, label in enumerate(selected_labels, start=1):
        row = rng.choice(by_label[label])
        image_id = str(row["image_id"])
        source_url = row["image"]["src"]
        payload = download_bytes(source_url)
        filename = f"{index:02d}_{safe_name(names[label])}_{safe_name(image_id)}.jpg"
        target = images_dir / filename
        target.write_bytes(payload)
        with Image.open(target) as image:
            image.verify()
        with Image.open(target) as image:
            width, height = image.size
            image_format = image.format
        if image_format not in ("JPEG", "PNG", "WEBP"):
            target.unlink(missing_ok=True)
            raise ValueError(f"unsupported downloaded format for {image_id}: {image_format}")
        records.append({
            "input_ref": target.relative_to(ROOT).as_posix(),
            "filename": filename,
            "image_id": image_id,
            "label_id": label,
            "label_name": names[label],
            "split": SPLIT,
            "width": width,
            "height": height,
            "format": image_format,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "source_dataset": DATASET,
        })
        print(f"[{index}/{args.count}] {image_id} ({names[label]}) {width}x{height}", flush=True)

    manifest = {
        "dataset": DATASET,
        "split": SPLIT,
        "sample_method": "one deterministically selected image per distinct label from the first 100 test rows",
        "seed": args.seed,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "count": len(records),
        "license": LICENSE,
        "official_dataset_page": OFFICIAL_PAGE,
        "dataset_card": DATASET_CARD,
        "citation": (
            "Parkhi, O. M., Vedaldi, A., Zisserman, A., and Jawahar, C. V. "
            "Cats and Dogs. IEEE Conference on Computer Vision and Pattern Recognition, 2012."
        ),
        "copyright_notice": (
            "The Oxford-IIIT Pet dataset is offered under CC BY-SA 4.0; "
            "copyright in the photographs remains with the original image owners. "
            "Retain attribution and license notices when redistributing."
        ),
        "images": records,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    readme = f"""# Oxford-IIIT Pet — small T20 benchmark subset

This folder contains {len(records)} images from the test split of {DATASET}.
The subset contains one image from each of {len(records)} distinct pet-breed labels.
It is intended for pipeline/performance testing, not model accuracy claims.

- Official dataset page: {OFFICIAL_PAGE}
- Dataset card: {DATASET_CARD}
- License stated by the dataset: {LICENSE}
- Citation: Parkhi et al., Cats and Dogs, CVPR 2012.
- The Oxford VGG page notes that image copyright remains with the original photographers.

The exact sample selection, label metadata, dimensions and SHA-256 checksums are in
manifest.json. The subset was selected deterministically using seed {args.seed}.
"""
    (output / "DATASET_CARD.md").write_text(readme, encoding="utf-8")
    print(f"Downloaded {len(records)} images to {output}", flush=True)
    print(f"Total bytes: {sum(x['bytes'] for x in records)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
