"""
analysis/report_multi.py — Sinh metrics + tables cho NHIỀU model (đọc 1 file runs.jsonl gộp).
Tái dùng metrics.aggregate (gom theo model|strategy). Xuất:
  results/combined/metrics.json
  results/combined/tables/{trajectory, by_metric, capability, depth, efficiency_cost}.md
Chạy: python experiment/analysis/report_multi.py
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from core.config import load_settings
from metrics.aggregate import aggregate

# giá USD/M (in,out) để tính cost
PRICE = {"gemini-flash": (0.30, 2.50), "gpt4o-mini": (0.15, 0.60),
         "qwen-vl": (0.80, 1.00), "qwen3-32b": (0.10, 0.42)}
MODELS = ["gemini-flash", "gpt4o-mini", "qwen-vl", "qwen3-32b"]
STRATS = ["no_memory", "retrieval", "summary", "update"]


def main():
    st = load_settings()
    st.paths["results_dir"] = "experiment/results/combined"
    agg = aggregate(st)                          # key = "model|strategy"
    rdir = st.abspath("results_dir"); tdir = rdir / "tables"; tdir.mkdir(parents=True, exist_ok=True)
    (rdir / "metrics.json").write_text(json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8")

    def g(model, strat): return agg.get(f"{model}|{strat}", {})

    def matrix(title, fn, fname):
        L = [f"## {title}", "| model | " + " | ".join(STRATS) + " | **TB** |", "|" + "---|" * (len(STRATS) + 2)]
        for m in MODELS:
            vals = [fn(g(m, s)) for s in STRATS]
            avg = sum(v for v in vals if isinstance(v, (int, float))) / len(vals)
            L.append(f"| {m} | " + " | ".join(f"{v:.2f}" if isinstance(v, (int, float)) else str(v) for v in vals) + f" | **{avg:.2f}** |")
        (tdir / fname).write_text("\n".join(L), encoding="utf-8")
        return "\n".join(L)

    # 1) trajectory
    t1 = matrix("Trajectory (model × strategy)", lambda d: d.get("trajectory", 0), "trajectory.md")
    # 2) các metric chính
    matrix("Update correctness", lambda d: d.get("update_correctness", 0), "update_correctness.md")
    matrix("Regression rate (thấp=tốt)", lambda d: d.get("regression_rate", 0), "regression.md")
    matrix("Image-only (G3)", lambda d: d.get("image_only") or 0, "image_only.md")

    # 3) capability theo model (TB qua 4 strategy)
    caps = ["recall", "causal", "state_update", "abstraction", "constraint_tracking"]
    Lc = ["## Capability theo model (TB qua 4 strategy)", "| model | " + " | ".join(caps) + " |", "|" + "---|" * (len(caps) + 1)]
    for m in MODELS:
        row = []
        for cap in caps:
            xs = [g(m, s).get("capability", {}).get(cap) for s in STRATS]
            xs = [x for x in xs if x is not None]
            row.append(sum(xs) / len(xs) if xs else 0)
        Lc.append(f"| {m} | " + " | ".join(f"{v:.2f}" for v in row) + " |")
    (tdir / "capability.md").write_text("\n".join(Lc), encoding="utf-8")

    # 4) efficiency + cost theo model
    Le = ["## Efficiency + cost (full 160 run/model, chỉ subject)",
          "| model | tok_in | tok_out | latency/call | COST | ~VND |", "|---|---|---|---|---|---|"]
    cost_rows = {}
    for m in MODELS:
        ti = to = lat = nc = 0
        for s in STRATS:
            e = g(m, s).get("efficiency", {}); n = g(m, s).get("n_runs", 40)
            ti += e.get("tokens_in", 0) * n; to += e.get("tokens_out", 0) * n
            lat += e.get("latency_s", 0) * n; nc += e.get("n_calls", 0) * n
        pi, po = PRICE[m]; cost = (ti * pi + to * po) / 1e6
        cost_rows[m] = cost
        Le.append(f"| {m} | {ti:,} | {to:,} | {lat/nc:.1f}s | ${cost:.2f} | {cost*25400:,.0f} |")
    (tdir / "efficiency_cost.md").write_text("\n".join(Le), encoding="utf-8")

    print(t1)
    print("\n[saved metrics.json + tables/ -> results/combined]")


if __name__ == "__main__":
    main()
