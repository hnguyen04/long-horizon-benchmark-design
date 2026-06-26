"""
metrics/report.py — Từ aggregate() xuất artifact cho Section 7:
  results/tables/main_results.md, bilingual.md   (bảng markdown)
  results/figures/consistency_curve.png          (G2: đường cong quên)
  results/figures/failure_heatmap.png            (G5: strategy × loại lỗi)
  results/scores.csv                             (phẳng, 1 dòng/run, mở Excel)
  results/metrics.json                           (toàn bộ metric thô)
Label trong figure để TIẾNG ANH (font mặc định matplotlib không có dấu tiếng Việt).
"""
from __future__ import annotations
import json, csv
from core.config import Settings
from metrics.aggregate import aggregate


def _fig_consistency(agg, path):
    """Đường cong recall theo độ sâu horizon (G2): mỗi strategy 1 đường, x = đầu/giữa/cuối."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = [0, 1, 2]
    fig, ax = plt.subplots(figsize=(6, 4))
    for k in sorted(agg):
        ys = [agg[k]["consistency_by_depth"][d] for d in xs]
        ax.plot(xs, ys, marker="o", label=k.split("|")[1])      # nhãn = tên strategy
    ax.set_xticks(xs); ax.set_xticklabels(["early", "middle", "late"])
    ax.set_xlabel("Position in horizon"); ax.set_ylabel("Recall score"); ax.set_ylim(0, 1.02)
    ax.set_title("Consistency by depth (G2)"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def _fig_failure_heatmap(agg, path):
    """Heatmap strategy (hàng) × loại lỗi manifested (cột), ô = số stage fail (G5)."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    manifs = ["attention_dilution", "regression", "cascading_failure", "stalling"]
    keys = sorted(agg)
    M = np.array([[agg[k]["failure_profile"].get(m, 0) for m in manifs] for k in keys], dtype=float)
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(M, cmap="Reds", aspect="auto")
    ax.set_xticks(range(len(manifs))); ax.set_xticklabels(manifs, rotation=30, ha="right")
    ax.set_yticks(range(len(keys))); ax.set_yticklabels([k.split("|")[1] for k in keys])
    for i in range(len(keys)):
        for j in range(len(manifs)):
            ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=9)
    ax.set_title("Failure profile by strategy (G5)"); fig.colorbar(im, label="# fail")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def build_report(st: Settings, tracer):
    agg = aggregate(st)
    rdir = st.abspath("results_dir")
    (rdir / "tables").mkdir(parents=True, exist_ok=True)
    (rdir / "figures").mkdir(parents=True, exist_ok=True)

    # metrics.json (thô — để debug / tra cứu)
    (rdir / "metrics.json").write_text(json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8")

    # Table 1 — main results
    t1 = ["| model\\|strategy | traj | final | update | regression | tok_in | tok_out | latency_s |",
          "|---|---|---|---|---|---|---|---|"]
    for k in sorted(agg):
        v = agg[k]; e = v["efficiency"]
        t1.append(f"| {k} | {v['trajectory']} | {v['final']} | {v['update_correctness']} | "
                  f"{v['regression_rate']} | {e['tokens_in']} | {e['tokens_out']} | {e['latency_s']} |")
    (rdir / "tables" / "main_results.md").write_text("\n".join(t1), encoding="utf-8")

    # Table 3 — bilingual + image-only
    t3 = ["| model\\|strategy | EN | VI | code-switch | image-only |", "|---|---|---|---|---|"]
    for k in sorted(agg):
        b = agg[k]["bilingual"]
        t3.append(f"| {k} | {b.get('en','-')} | {b.get('vi','-')} | {b.get('code-switch','-')} | "
                  f"{agg[k]['image_only']} |")
    (rdir / "tables" / "bilingual.md").write_text("\n".join(t3), encoding="utf-8")

    # scores.csv — phẳng 1 dòng/run
    runs = [json.loads(l) for l in (rdir / "runs.jsonl").open(encoding="utf-8") if l.strip()]
    with (rdir / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "strategy", "model", "trajectory", "final",
                    "tokens_in", "tokens_out", "latency_s", "n_calls"])
        for r in runs:
            w.writerow([r["case_id"], r["strategy"], r["model"], r["trajectory_score"], r["final_score"],
                        r["tokens_in"], r["tokens_out"], r["latency_s"], r["n_calls"]])

    # figures
    _fig_consistency(agg, rdir / "figures" / "consistency_curve.png")
    _fig_failure_heatmap(agg, rdir / "figures" / "failure_heatmap.png")

    tracer.info(f"[bold green]Report xong[/bold green] -> {rdir}\\tables, \\figures, scores.csv, metrics.json")
