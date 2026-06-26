"""
data/loader.py — Đọc file .json trong benchmark/cases/ thành object Case (core/types.py).

JSON trong case lồng khá sâu (task.final_answer.fields, stages[].ground_truth.fields...).
Loader "làm phẳng" những phần hay dùng để code phía sau gọn hơn.
"""
from __future__ import annotations
import json, glob, os
from pathlib import Path
from core.types import Case, Event, Stage, Field


def _mk_field(d: dict) -> Field:
    """1 phần tử 'fields' trong JSON -> object Field. d.get(k, default) = lấy key, thiếu thì default."""
    return Field(
        key=d["key"],
        match=d["match"],
        weight=float(d.get("weight", 1.0)),
        critical=bool(d.get("critical", False)),
        evidence_events=d.get("evidence_events", []),
        keywords=d.get("keywords", []),
    )


def _mk_event(d: dict) -> Event:
    return Event(
        event_id=d["event_id"], type=d.get("type", ""), speaker=d.get("speaker", ""),
        language=d.get("language", "en"), modality=d.get("modality", "text"),
        content=d.get("content", ""), media=d.get("media"), runtime=d.get("runtime"),
        turn_ref=d.get("turn_ref", []),
    )


def _mk_stage(d: dict) -> Stage:
    probe = d["probe"]
    gt = d["ground_truth"]
    fail = d.get("failure_if_wrong", {})
    return Stage(
        stage_id=d["stage_id"], title=d.get("title", ""), capability=d.get("capability", ""),
        covers_events=d.get("covers_events", []),
        probe_question=probe["question"], probe_lang=probe.get("lang", "en"),
        probe_schema=probe.get("answer_schema", {}),
        gold_answer=gt.get("answer", {}),
        gold_fields=[_mk_field(f) for f in gt.get("fields", [])],
        failure_root_cause=fail.get("root_cause", ""),
        failure_manifested=fail.get("manifested", ""),
        anchor=d.get("anchor"),
    )


def parse_case(d: dict) -> Case:
    task = d["task"]
    out = task["output_spec"]
    fa = task.get("final_answer", {})
    return Case(
        case_id=d["case_id"], source=d.get("source", {}), meta=d.get("meta", {}),
        goal_text=task["goal"]["text"], goal_lang=task["goal"].get("lang", "en"),
        output_schema=out.get("answer_schema", {}), constraints=out.get("constraints", []),
        final_answer=fa.get("answer", {}),
        final_fields=[_mk_field(f) for f in fa.get("fields", [])],
        events=[_mk_event(e) for e in d.get("events", [])],
        stages=[_mk_stage(s) for s in d.get("stages", [])],
        fail_threshold=d.get("evaluation", {}).get("fail_threshold", 0.5),
    )


def load_one(path: str | Path) -> Case:
    with open(path, "r", encoding="utf-8") as f:
        return parse_case(json.load(f))


def load_cases(cases_dir: str | Path, which="all") -> list[Case]:
    """Đọc nhiều case. which = 'all' | list id ['case-001'] | 'first:N'."""
    paths = sorted(glob.glob(os.path.join(str(cases_dir), "case-*.json")))
    cases = [load_one(p) for p in paths]
    if which == "all" or which is None:
        return cases
    if isinstance(which, str) and which.startswith("first:"):
        return cases[: int(which.split(":")[1])]
    if isinstance(which, list):
        keep = set(which)
        return [c for c in cases if c.case_id in keep]
    return cases


def load_image(assets_dir: str | Path, asset_path: str, max_side: int = 1024) -> bytes | None:
    """Đọc 1 ảnh ra bytes (gửi model vision), DOWNSCALE về tối đa max_side px + re-encode JPEG.
    Giảm token mạnh (OpenAI tính ảnh full-size rất đắt -> cũng tránh vượt TPM/429). Thiếu file -> None."""
    if not asset_path:
        return None
    full = Path(assets_dir) / asset_path
    if not full.exists():
        return None
    raw = full.read_bytes()
    try:
        import io
        from PIL import Image, ImageFile
        ImageFile.LOAD_TRUNCATED_IMAGES = True       # ảnh cụt -> load phần có + điền, re-encode sạch (tránh 400 ở 1 số provider)
        img = Image.open(io.BytesIO(raw))
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side))      # giữ tỉ lệ, cạnh dài <= max_side
        if img.mode != "RGB":
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()
    except Exception:
        return raw                                   # PIL lỗi -> dùng ảnh gốc
