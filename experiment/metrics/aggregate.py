"""
metrics/aggregate.py — Biến results/runs.jsonl (mỗi dòng = 1 run) thành các METRIC tổng hợp
theo từng cặp (model, strategy).

Vì sao phải "join" với case:
  runs.jsonl CHỈ lưu điểm + capability + depth_third của từng stage, KHÔNG lưu ngôn ngữ probe
  hay event có ảnh hay không. Hai thứ đó nằm trong file case gốc (benchmark/cases/*.json).
  Nên ta đọc lại case để dựng bảng tra cứu (case_id, stage_id) -> {lang, is_image}, rồi ghép vào.

9 metric mỗi (model, strategy) — bám các novelty của paper:
  trajectory / final          : điểm tổng thể
  consistency_by_depth (G2)   : điểm recall theo 1/3 đầu/giữa/cuối horizon (đường cong quên)
  capability                  : điểm trung bình theo từng năng lực
  update_correctness          : điểm trung bình các stage state_update
  regression_rate (G5)        : tỉ lệ stage state_update fail vì trả GIÁ TRỊ CŨ (manifested=regression)
  failure_profile (G5)        : đếm các loại lỗi (manifested) trong các stage fail
  bilingual (G3)              : điểm tách theo ngôn ngữ probe (en / vi / code-switch)
  image_only (G3)             : điểm các stage mà bằng chứng nằm trong ẢNH
  efficiency                  : token / latency / số call trung bình mỗi run
"""
from __future__ import annotations
import json, collections
from core.config import Settings
from data.loader import load_cases


def _lang_group(lang) -> str:
    """probe.lang có thể là 'en'/'vi' (chuỗi) hoặc ['vi','en'] (list = code-switch)."""
    return "code-switch" if isinstance(lang, list) else lang


def aggregate(st: Settings) -> dict:
    # ---- 1) Đọc toàn bộ run đã chạy ----
    path = st.abspath("results_dir") / "runs.jsonl"
    runs = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]

    # ---- 2) Dựng bảng tra cứu từ case: (case_id, stage_id) -> {lang, is_image} ----
    meta = {}
    for c in load_cases(st.abspath("cases_dir"), "all"):
        ev_mod = {e.event_id: e.modality for e in c.events}      # event_id -> 'text'/'image'/'multimodal'
        for s in c.stages:
            # stage được coi là "image-only" nếu CÓ event bằng chứng là ảnh
            is_img = any(ev_mod.get(e) in ("image", "multimodal")
                         for f in s.gold_fields for e in f.evidence_events)
            meta[(c.case_id, s.stage_id)] = {"lang": _lang_group(s.probe_lang), "is_image": is_img}

    # ---- 3) Gom run theo (model, strategy) ----
    # defaultdict(list): truy cập key chưa có -> tự tạo list rỗng (khỏi phải kiểm tra tồn tại)
    groups = collections.defaultdict(list)
    for r in runs:
        groups[(r["model"], r["strategy"])].append(r)

    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0           # trung bình an toàn (list rỗng -> 0)
    out = {}

    # ---- 4) Tính metric cho từng nhóm ----
    for (model, strat), rs in groups.items():
        depth = collections.defaultdict(list)      # third(0/1/2) -> [điểm recall]   (G2)
        cap = collections.defaultdict(list)        # capability   -> [điểm stage]
        lang = collections.defaultdict(list)       # lang group   -> [điểm stage]    (G3)
        img = []                                   # [điểm stage image-only]          (G3)
        fail_manif = collections.Counter()         # manifested   -> số lần fail      (G5)
        su_scores = []                             # điểm các stage state_update
        su_total = su_regress = 0                  # đếm state_update + số lần regression
        tin = tout = lat = ncalls = 0              # cộng dồn chi phí

        for r in rs:
            tin += r["tokens_in"]; tout += r["tokens_out"]
            lat += r["latency_s"]; ncalls += r["n_calls"]
            for s in r["stage_results"]:
                m = meta.get((r["case_id"], s["stage_id"]), {})  # lang + is_image của stage này
                cap[s["capability"]].append(s["stage_score"])

                if s["capability"] == "recall":                  # G2: chỉ recall mới vẽ đường cong quên
                    depth[s["depth_third"]].append(s["stage_score"])
                if s["capability"] == "state_update":
                    su_scores.append(s["stage_score"]); su_total += 1

                lang[m.get("lang", "?")].append(s["stage_score"])
                if m.get("is_image"):
                    img.append(s["stage_score"])

                # stage fail + có nhãn lỗi -> đếm loại lỗi
                if not s["passed"] and s.get("failure"):
                    man = s["failure"]["manifested"]
                    fail_manif[man] += 1
                    if s["capability"] == "state_update" and man == "regression":
                        su_regress += 1                          # fail kiểu "trả giá trị cũ"

        n = len(rs)
        out[f"{model}|{strat}"] = {
            "n_runs": n,
            # trajectory = mean(trajectory_score) trên các run của nhóm; final tương tự
            "trajectory": round(mean([r["trajectory_score"] for r in rs]), 3),
            "final": round(mean([r["final_score"] for r in rs]), 3),
            # G2:  consistency[third] = mean{ stage_score : capability=recall, depth_third=third }
            #      đường cong đầu→cuới tụt mạnh = quên; phẳng = giữ trí nhớ tốt
            "consistency_by_depth": {d: round(mean(depth[d]), 3) for d in (0, 1, 2)},
            #      capability[c] = mean{ stage_score : capability=c }
            "capability": {k: round(mean(v), 3) for k, v in cap.items()},
            #      update_correctness = mean{ stage_score : capability=state_update }
            "update_correctness": round(mean(su_scores), 3),
            # G5:  regression_rate = #{state_update FAIL & manifested=regression} / #{state_update stages}
            "regression_rate": round(su_regress / su_total, 3) if su_total else 0.0,
            #      failure_profile = đếm manifested trên TẤT CẢ stage fail (Counter -> dict)
            "failure_profile": dict(fail_manif),
            # G3:  bilingual[g] = mean{ stage_score : probe.lang nhóm = g }   (g = en/vi/code-switch)
            "bilingual": {k: round(mean(v), 3) for k, v in lang.items()},
            #      image_only = mean{ stage_score : stage có evidence là ẢNH }   (None nếu nhóm không có stage ảnh)
            "image_only": round(mean(img), 3) if img else None,
            #      efficiency = trung bình chi phí MỖI run (token/latency/#call)
            "efficiency": {
                "tokens_in": tin // n, "tokens_out": tout // n,
                "latency_s": round(lat / n, 1), "n_calls": ncalls // n,
            },
        }
    return out
