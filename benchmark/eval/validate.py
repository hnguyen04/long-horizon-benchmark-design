#!/usr/bin/env python
"""Auto-validate 1 converted case (Tầng A của verify.md). Usage: python validate.py <case.json>"""
import json, sys, os, re

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCHEMA = os.path.join(ROOT, "schema", "case.schema.json")

CAP_ANCHOR = {"A": "recall", "B": "causal", "C": "state_update", "D": "abstraction"}


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def check(case):
    errs, warns = [], []

    # A1 — JSON Schema
    try:
        import jsonschema
        jsonschema.validate(case, load(SCHEMA))
    except ImportError:
        warns.append("jsonschema chưa cài — bỏ qua A1")
    except Exception as e:
        errs.append(f"A1 schema: {str(e).splitlines()[0]}")

    event_ids = {e["event_id"] for e in case.get("events", [])}

    # A2 — ref toàn vẹn
    for st in case.get("stages", []):
        for ev in st.get("covers_events", []):
            if ev not in event_ids:
                errs.append(f"A2 stage {st['stage_id']}: covers_events '{ev}' không tồn tại")
        for f in st.get("ground_truth", {}).get("fields", []):
            for ev in f.get("evidence_events", []):
                if ev not in event_ids:
                    errs.append(f"A2 stage {st['stage_id']} field {f['key']}: evidence '{ev}' không tồn tại")
            # A4 — evidence ⊆ covers
            if not set(f.get("evidence_events", [])).issubset(set(st.get("covers_events", []))):
                errs.append(f"A4 stage {st['stage_id']} field {f['key']}: evidence_events ⊄ covers_events")
    for gc in case.get("task", {}).get("goal_changes", []):
        if gc["at_event"] not in event_ids:
            errs.append(f"A2 goal_change at_event '{gc['at_event']}' không tồn tại")

    # A3 — stage density + spread
    n_ev, n_st = len(event_ids), len(case.get("stages", []))
    if n_ev:
        if not (3 <= n_st <= 12):
            errs.append(f"A3 #stage={n_st} ngoài [3,12]")
        elif not (n_ev / 10 - 1 <= n_st <= n_ev / 4 + 2):
            warns.append(f"A3 mật độ stage: {n_st} stage / {n_ev} event (gợi ý ~1/6-10)")
        # spread: recall stage in each third (by min evidence event index)
        idx = {e["event_id"]: i for i, e in enumerate(case["events"])}
        thirds = [False, False, False]
        for st in case["stages"]:
            if st["capability"] == "recall":
                evs = [idx[e] for f in st["ground_truth"]["fields"] for e in f.get("evidence_events", []) if e in idx]
                if evs:
                    thirds[min(2, int(min(evs) / max(1, n_ev) * 3))] = True
        if not all(thirds):
            warns.append(f"A3 recall-probe chưa rải đều 3 phần horizon: {thirds}")

    # A5 — ground_truth keys
    for st in case.get("stages", []):
        ans = st.get("ground_truth", {}).get("answer", {})
        fields = st.get("ground_truth", {}).get("fields", [])
        if not fields:
            errs.append(f"A5 stage {st['stage_id']}: không có fields")
        for f in fields:
            if f["key"] not in ans:
                errs.append(f"A5 stage {st['stage_id']}: field '{f['key']}' ∉ answer")

    # A6 — bilingual interleaving (G3): cần đan xen EN/VI/mix; VI ở vị trí reasoning; ≥1 code-switch
    def langs(ev):
        l = ev["language"]
        return l if isinstance(l, list) else [l]
    events = case.get("events", [])
    vi_events = [e for e in events if "vi" in langs(e)]
    en_events = [e for e in events if "en" in langs(e)]
    cs_events = [e for e in events if isinstance(e["language"], list)]
    covered = {ev for st in case.get("stages", []) for ev in st.get("covers_events", [])}
    vi_in_covered = any("vi" in langs(e) for e in events if e["event_id"] in covered)
    goal_vi = case["task"]["goal"]["lang"] == "vi"
    if not vi_events:
        errs.append("A6 không có event tiếng Việt (G3)")
    if not en_events:
        errs.append("A6 không có event tiếng Anh (cần đan xen EN/VI)")
    if not cs_events:
        errs.append("A6 không có event code-switch (mix VI+EN) — cần ≥1")
    if not (vi_in_covered or goal_vi):
        errs.append("A6 VI không nằm ở vị trí reasoning (event được stage cover hoặc goal)")
    if n_ev and not (0.10 <= len(vi_events) / n_ev <= 0.70):
        warns.append(f"A6 tỉ lệ VI = {len(vi_events)}/{n_ev} (đan xen hợp lý ~15-50%)")

    # A13 — final_answer nên 3-5 field (tăng reasoning, theo plan 2.1)
    fa = case["task"]["final_answer"]["fields"]
    if len(fa) < 3:
        warns.append(f"A13 final_answer chỉ {len(fa)} field (gợi ý 3-5, tăng reasoning)")

    # A7 — multimodal asset
    for e in case.get("events", []):
        if e["modality"] == "image":
            if not e.get("media") or not e["media"].get("asset_path"):
                errs.append(f"A7 event {e['event_id']}: image nhưng thiếu media.asset_path")
            else:
                ap = os.path.join(ROOT, e["media"]["asset_path"])
                if not os.path.exists(ap):
                    warns.append(f"A7 event {e['event_id']}: asset không tồn tại trên đĩa ({e['media']['asset_path']})")

    # A8 — runtime (AMA)
    if case["source"]["benchmark"] == "AMA-Bench":
        if not any(e.get("runtime") for e in case.get("events", [])):
            errs.append("A8 AMA nhưng không event nào có runtime (G4)")

    # A9 — failure tags union
    manifested = {st["failure_if_wrong"]["manifested"] for st in case.get("stages", [])}
    if set(case.get("failure_tags", [])) != manifested:
        warns.append(f"A9 failure_tags {sorted(case.get('failure_tags', []))} ≠ hợp manifested {sorted(manifested)}")

    # A10 — anchor consistency (AMA)
    for st in case.get("stages", []):
        a = st.get("anchor")
        if a and a.get("ama_type"):
            exp = CAP_ANCHOR.get(a["ama_type"])
            if exp and exp != st["capability"]:
                errs.append(f"A10 stage {st['stage_id']}: anchor {a['ama_type']}→{exp} ≠ capability {st['capability']}")

    # A11 — horizon
    if case["meta"]["horizon"] != n_ev:
        errs.append(f"A11 meta.horizon={case['meta']['horizon']} ≠ #event={n_ev}")

    return errs, warns


def main():
    if len(sys.argv) < 2:
        print("usage: python validate.py <case.json>"); sys.exit(2)
    case = load(sys.argv[1])
    errs, warns = check(case)
    cid = case.get("case_id", "?")
    for w in warns:
        print(f"  [warn] {w}")
    if errs:
        print(f"FAIL {cid} — {len(errs)} lỗi:")
        for e in errs:
            print(f"  [ERR] {e}")
        sys.exit(1)
    print(f"PASS {cid} ({len(warns)} warn)")


if __name__ == "__main__":
    main()
