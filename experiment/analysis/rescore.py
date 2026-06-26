"""
analysis/rescore.py — Chấm LẠI stage từ raw_answer ĐÃ LƯU (KHỎI chạy lại model -> tiết kiệm API).

- exact/contains/set_exact/set_contains: tính lại tức thì (LOCAL, 0 API).
- semantic/set_semantic: GIỮ điểm cũ trong field_scores (không gọi judge lại).
- Cập nhật stage_score, passed, failure, trajectory_score theo benchmark HIỆN TẠI.
- KHÔNG đụng final_score (raw_answer của final không lưu trong record).

Dùng khi sửa match-type/gold ở benchmark mà muốn cập nhật điểm trên data đã chạy.
Chạy:  python experiment/analysis/rescore.py <in.jsonl> <out.jsonl>
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from core.config import load_settings
from data.loader import load_cases
from scoring.match import score_field

LOCAL = {"exact", "contains", "set_exact", "set_contains"}   # chấm được offline


def rescore(in_path, out_path):
    st = load_settings()
    cases = {c.case_id: c for c in load_cases(st.abspath("cases_dir"), "all")}
    ft = st.fail_threshold
    rows = [json.loads(l) for l in open(in_path, encoding="utf-8") if l.strip()]
    n_changed = 0
    for r in rows:
        case = cases.get(r["case_id"])
        if not case:
            continue
        stmap = {s.stage_id: s for s in case.stages}
        for sr in r["stage_results"]:
            stage = stmap.get(sr["stage_id"])
            if not stage:
                continue
            ans = sr.get("raw_answer") or {}
            old_fs = sr.get("field_scores", {})
            fs, tw, acc, ok = {}, 0.0, 0.0, True
            for f in stage.gold_fields:
                if f.match in LOCAL:
                    s = score_field(f, ans.get(f.key), stage.gold_answer.get(f.key), None)
                else:                                   # semantic/set_semantic -> giữ điểm judge cũ
                    s = old_fs.get(f.key, 0.0)
                fs[f.key] = s
                acc += s * f.weight; tw += f.weight
                if f.critical and s < 0.5:
                    ok = False
            new_score = acc / tw if tw else 0.0
            if abs(new_score - sr.get("stage_score", -1)) > 1e-9:
                n_changed += 1
            sr["field_scores"] = fs
            sr["stage_score"] = new_score
            sr["passed"] = (new_score >= ft) and ok
            sr["failure"] = None if sr["passed"] else {
                "root_cause": stage.failure_root_cause, "manifested": stage.failure_manifested}
        ss = [s["stage_score"] for s in r["stage_results"]]
        r["trajectory_score"] = sum(ss) / len(ss) if ss else 0.0
    with open(out_path, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"rescore: {len(rows)} run, {n_changed} stage đổi điểm -> {out_path}")


if __name__ == "__main__":
    rescore(sys.argv[1], sys.argv[2])
