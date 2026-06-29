"""
publish/build_dataset.py — Package the benchmark for a HuggingFace dataset.
Produces publish/dataset/:
  cases.jsonl        (primary; keeps nested structure — datasets.load_dataset('json') reads it)
  cases.parquet      (if pyarrow available)
  cases_index.csv    (flat, 1 row/case for quick browsing)
  README.md          (dataset card: description + coverage + per-source license + image policy)
Does NOT package image bytes (third-party copyright) — only media{asset_path, caption, source_url}.
Run:  python experiment/publish/build_dataset.py
"""
import sys, os, json, glob, csv, collections
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
CASES = os.path.join(ROOT, "benchmark", "cases")
OUT = os.path.join(os.path.dirname(__file__), "dataset")
os.makedirs(OUT, exist_ok=True)

cases = [json.load(open(p, encoding="utf-8")) for p in sorted(glob.glob(os.path.join(CASES, "case-*.json")))]

# 1) cases.jsonl
with open(os.path.join(OUT, "cases.jsonl"), "w", encoding="utf-8") as f:
    for c in cases:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")

# 2) parquet (best-effort)
try:
    import pandas as pd
    # parquet dislikes deeply-nested structures -> store events/stages/task as json-string columns
    flat = []
    for c in cases:
        flat.append({"case_id": c["case_id"],
                     "source": json.dumps(c["source"], ensure_ascii=False),
                     "meta": json.dumps(c["meta"], ensure_ascii=False),
                     "task": json.dumps(c["task"], ensure_ascii=False),
                     "events": json.dumps(c["events"], ensure_ascii=False),
                     "stages": json.dumps(c["stages"], ensure_ascii=False),
                     "failure_tags": json.dumps(c.get("failure_tags", []), ensure_ascii=False)})
    pd.DataFrame(flat).to_parquet(os.path.join(OUT, "cases.parquet"), index=False)
    parquet_ok = True
except Exception as e:
    parquet_ok = False
    print("parquet skip:", e)

# 3) cases_index.csv (flat)
with open(os.path.join(OUT, "cases_index.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["case_id", "source", "domain", "n_events", "n_stages", "capabilities", "languages", "has_image"])
    for c in cases:
        m = c["meta"]
        w.writerow([c["case_id"], c["source"]["benchmark"], m.get("domain", ""),
                    len(c["events"]), len(c["stages"]), "|".join(m["capabilities"]),
                    "|".join(m["languages"]), "image" in m["modalities"]])

# 4) coverage for the card
by_src = collections.Counter(c["source"]["benchmark"] for c in cases)
n_stage = sum(len(c["stages"]) for c in cases)
caps = collections.Counter(cap for c in cases for cap in c["meta"]["capabilities"])
langs = collections.Counter(l for c in cases for l in c["meta"]["languages"])
n_img = sum(1 for c in cases if "image" in c["meta"]["modalities"])

card = f"""---
license: cc-by-nc-4.0
language: [en, vi]
task_categories: [question-answering]
tags: [agent-memory, long-horizon, multilingual, multimodal, benchmark]
---

# Long-Horizon Agent-Memory Benchmark

A benchmark for evaluating **agent memory and long-horizon consistency**. Each case is an
*event stream* (a multi-step conversation/trajectory) overlaid with *stages* that probe
individual memory capabilities, each carrying a *failure-mode* label.

## Structure ({len(cases)} cases, {n_stage} stages)
- `events[]` — the full incremental event stream (one record per line in `cases.jsonl`).
- `stages[]` — a sparse scoring overlay: each stage has a `capability`, a `probe`,
  `ground_truth` (field-level, 6 match types), and `failure_if_wrong`.
- `task.final_answer`, `output_spec` (answer schema + constraints).
- Full field definitions: see `case.schema.json` in the code repository.

## Coverage
- **Sources:** {dict(by_src)} (converted from AMA-Bench / LongMemEval / LoCoMo).
- **Capabilities:** {dict(caps)}.
- **Languages:** {dict(langs)} (bilingual EN/VI, with intra-event code-switching).
- **With images:** {n_img}/{len(cases)} cases (multimodal).

## Source Attribution & Citation (please retain)
Every case is a **DERIVED / MODIFIED** work from the three benchmarks below. We re-instrument
each source: segmenting it into an event stream, adding field-level stages/probes/ground-truth,
imposing output constraints, interleaving Vietnamese, and attaching failure-mode labels. Each
case's `source` field records the original benchmark and its license.

- **AMA-Bench** — Patro et al., *AMA-Bench: Evaluating Long-Horizon Memory for Agentic Applications*,
  arXiv:2602.22769; github.com/AMA-Bench/AMA-Bench — **License: MIT**.
- **LongMemEval** — Wu et al., arXiv:2410.10813; github.com/xiaowu0162/LongMemEval — **License: MIT**.
- **LoCoMo** — Maharana et al., arXiv:2402.17753; github.com/snap-research/locomo — **License: CC BY-NC 4.0**.

## License (PER-SOURCE — important)
- Cases from **AMA-Bench / LongMemEval**: **MIT** (retain the source copyright notice).
- Cases from **LoCoMo**: **CC BY-NC 4.0** -> **non-commercial** + attribution + indicate-changes (stated above).
- `source.license` lets you filter per case. The dataset as a whole is released under
  **cc-by-nc-4.0** (the most restrictive of the mix).
- *Note:* MIT typically covers the source repository/code; commercial users should additionally
  verify the license of the underlying data.

## Images (multimodal) — NOT redistributed
This dataset **contains no image bytes**. The images are **third-party web content** (owned by
neither the original sources nor us). Each image event keeps only `media.asset_path`,
`media.caption`, and `media.source_url` (the original URL). Users fetch images from `source_url`
at their **own responsibility** for copyright, for research / non-commercial use only.

## Load
```python
from datasets import load_dataset
ds = load_dataset("json", data_files="cases.jsonl")
```
"""
open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write(card)

print(f"Built -> {OUT}")
print(" ", os.listdir(OUT), "| parquet:", parquet_ok)
