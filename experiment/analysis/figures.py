"""
analysis/figures.py — Sinh figures cross-model từ results/combined/runs.jsonl -> results/combined/figures/.
Label tiếng Anh (font matplotlib mặc định không có dấu tiếng Việt).
  1 consistency_curve   recall theo độ sâu, 4 strategy (G2)
  2 failure_heatmap     strategy × manifested (G5)
  3 capability_heatmap  strategy × capability
  4 cost_performance    scatter model: cost vs trajectory
  5 update_modeldep     update vs retrieval @ state_update, theo model (giả thuyết revised)
"""
import sys, os, json, collections
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "results", "combined")
FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
rows = [json.loads(l) for l in open(os.path.join(ROOT, "runs.jsonl"), encoding="utf-8") if l.strip()]
MODELS = ["gemini-flash", "gpt4o-mini", "qwen-vl", "qwen3-32b"]
STR = ["no_memory", "retrieval", "summary", "update"]
mean = lambda x: sum(x) / len(x) if x else 0
PRICE = {"gemini-flash": (0.30, 2.50), "gpt4o-mini": (0.15, 0.60), "qwen-vl": (0.80, 1.00), "qwen3-32b": (0.10, 0.42)}


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(FIG, name), dpi=120); plt.close(fig)


# 1) consistency curve (recall by depth)
dep = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    for s in r["stage_results"]:
        if s["capability"] == "recall":
            dep[r["strategy"]][s["depth_third"]].append(s["stage_score"])
fig, ax = plt.subplots(figsize=(6, 4))
for st in STR:
    ax.plot([0, 1, 2], [mean(dep[st][d]) for d in (0, 1, 2)], marker="o", label=st)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["early", "middle", "late"])
ax.set_xlabel("Position in horizon"); ax.set_ylabel("Recall score"); ax.set_ylim(0, 1.02)
ax.set_title("Recall consistency by depth (avg over 4 models)"); ax.legend(); ax.grid(alpha=.3)
save(fig, "consistency_curve.png")

# 2) failure heatmap (strategy × manifested)
mans = ["attention_dilution", "regression", "cascading_failure", "stalling"]
fc = collections.defaultdict(collections.Counter)
for r in rows:
    for s in r["stage_results"]:
        if not s["passed"] and s.get("failure"):
            fc[r["strategy"]][s["failure"]["manifested"]] += 1
M = np.array([[fc[st][m] for m in mans] for st in STR], float)
fig, ax = plt.subplots(figsize=(7, 4))
im = ax.imshow(M, cmap="Reds", aspect="auto")
ax.set_xticks(range(len(mans))); ax.set_xticklabels(mans, rotation=25, ha="right")
ax.set_yticks(range(len(STR))); ax.set_yticklabels(STR)
for i in range(len(STR)):
    for j in range(len(mans)):
        ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=9)
ax.set_title("Failure mode by strategy (count, 4 models)"); fig.colorbar(im)
save(fig, "failure_heatmap.png")

# 3) capability heatmap (strategy × capability)
caps = ["recall", "causal", "state_update", "abstraction", "constraint_tracking"]
cc = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    for s in r["stage_results"]:
        cc[r["strategy"]][s["capability"]].append(s["stage_score"])
C = np.array([[mean(cc[st][c]) for c in caps] for st in STR], float)
fig, ax = plt.subplots(figsize=(7.5, 4))
im = ax.imshow(C, cmap="YlGn", aspect="auto", vmin=0, vmax=1)
ax.set_xticks(range(len(caps))); ax.set_xticklabels(caps, rotation=20, ha="right")
ax.set_yticks(range(len(STR))); ax.set_yticklabels(STR)
for i in range(len(STR)):
    for j in range(len(caps)):
        ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=9)
ax.set_title("Strategy × capability (avg score, 4 models)"); fig.colorbar(im)
save(fig, "capability_heatmap.png")

# 4) cost-performance scatter
tj = collections.defaultdict(list); tok = collections.defaultdict(lambda: [0, 0])
for r in rows:
    tj[r["model"]].append(r["trajectory_score"])
    tok[r["model"]][0] += r["tokens_in"]; tok[r["model"]][1] += r["tokens_out"]
fig, ax = plt.subplots(figsize=(6, 4.2))
for m in MODELS:
    pi, po = PRICE[m]; cost = (tok[m][0] * pi + tok[m][1] * po) / 1e6
    ax.scatter(cost, mean(tj[m]), s=90)
    ax.annotate(m, (cost, mean(tj[m])), textcoords="offset points", xytext=(6, 4), fontsize=9)
ax.set_xlabel("Cost (USD, full 160 runs, subject)"); ax.set_ylabel("Mean trajectory")
ax.set_title("Cost vs performance per model"); ax.grid(alpha=.3)
save(fig, "cost_performance.png")

# 5) update model-dependence @ state_update
su = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    for s in r["stage_results"]:
        if s["capability"] == "state_update":
            su[r["model"]][r["strategy"]].append(s["stage_score"])
x = np.arange(len(MODELS)); w = 0.35
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(x - w / 2, [mean(su[m]["update"]) for m in MODELS], w, label="update")
ax.bar(x + w / 2, [mean(su[m]["retrieval"]) for m in MODELS], w, label="retrieval")
ax.set_xticks(x); ax.set_xticklabels(MODELS, rotation=10); ax.set_ylabel("state_update score")
ax.set_title("update vs retrieval @ state_update (update wins only on strong models)"); ax.legend(); ax.grid(alpha=.3, axis="y")
save(fig, "update_modeldep.png")

print("Đã sinh 5 figures ->", FIG)
print(os.listdir(FIG))
