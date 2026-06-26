"""
experiment/ui.py — Giao diện Streamlit chạy thí nghiệm không cần gõ lệnh.
Chạy:  .venv\\Scripts\\streamlit.exe run experiment/ui.py

- Chọn model (subject): model thiếu API key trong .env -> checkbox DISABLE.
- Chọn strategy (nhiều) + case (nhiều, hoặc tất cả).
- Sửa config trực tiếp; mặc định lấy từ config.yaml. `paths` KHÔNG hiện trên UI (giữ nguyên).
- Bấm Chạy -> ghi 1 config tạm -> gọi run.py --config qua subprocess -> stream log live.
"""
import sys, os, subprocess, yaml
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
sys.path.insert(0, str(EXP))
from core.config import load_settings          # nạp .env + đọc config

st.set_page_config(page_title="LHB Experiment Runner", layout="wide")
st.title("🧪 Long-Horizon Benchmark — Experiment Runner")

load_settings()                                 # nạp .env -> os.environ có API key
default_cfg = yaml.safe_load(open(EXP / "config.yaml", encoding="utf-8"))


@st.cache_data
def _load_horizons():
    """case_id -> số event (đọc 1 lần, cache)."""
    import json
    out = {}
    for p in (ROOT / "benchmark" / "cases").glob("case-*.json"):
        try:
            out[p.stem] = len(json.load(open(p, encoding="utf-8"))["events"])
        except Exception:
            out[p.stem] = "?"
    return out

# 1) MODEL — disable nếu thiếu API key trong .env
st.subheader("1. Model (subject)")
subject_models = [m for m in default_cfg["models"] if m["role"] == "subject"]
sel_models = []
cols = st.columns(len(subject_models))
for i, m in enumerate(subject_models):
    has_key = bool(os.environ.get(m["api_key_env"]))
    with cols[i]:
        on = st.checkbox(m["name"], value=(has_key and m["name"] in default_cfg["run"].get("models", [])),
                         disabled=not has_key, key=f"m_{m['name']}")
        st.caption(f"✅ {m['api_key_env']}" if has_key else f"❌ thiếu {m['api_key_env']} (disabled)")
        if on and has_key:
            sel_models.append(m["name"])

# 2) STRATEGY (nhiều)
st.subheader("2. Strategy")
sel_strats = st.multiselect("Chọn strategy", default_cfg["strategies"], default=default_cfg["strategies"])

# 3) CASES (nhiều) — kèm số event mỗi case; KHÔNG mặc định chọn tất cả
st.subheader("3. Cases")
all_cases = sorted(p.stem for p in (ROOT / "benchmark" / "cases").glob("case-*.json"))
horizons = _load_horizons()
use_all = st.checkbox(f"Tất cả ({len(all_cases)} case)", value=False)
if use_all:
    sel_cases = all_cases
else:
    sel_cases = st.multiselect("Chọn case", all_cases,
                               format_func=lambda c: f"{c}  ·  {horizons.get(c, '?')} events")

# 4) CONFIG (sửa được; mặc định = config.yaml). paths KHÔNG hiện.
st.subheader("4. Cấu hình (mặc định lấy từ config.yaml)")
c1, c2, c3 = st.columns(3)
with c1:
    throttle = st.number_input("throttle_rpm", 1, 600, int(default_cfg["run"]["throttle_rpm"]))
    workers = st.number_input("workers", 1, 16, int(default_cfg["run"]["workers"]))
with c2:
    retries = st.number_input("max_retries", 1, 20, int(default_cfg["run"]["max_retries"]))
    fail_thr = st.number_input("fail_threshold", 0.0, 1.0, float(default_cfg["scoring"]["fail_threshold"]), 0.05)
with c3:
    run_label = st.text_input("run_label (pass Langfuse)", default_cfg["run"].get("run_label", ""))
    batch = st.checkbox("batch_probes", value=bool(default_cfg["run"]["batch_probes"]))
with st.expander("strategy_params (nâng cao, YAML)"):
    sp_text = st.text_area("strategy_params", yaml.safe_dump(default_cfg["strategy_params"], allow_unicode=True), height=140)

# 5) CHẠY
st.subheader("5. Chạy")
n = (len(all_cases) if use_all else len(sel_cases)) * len(sel_strats) * len(sel_models)
st.caption(f"Sẽ chạy **{n}** run" if n else "Chọn đủ model/strategy/case")
if st.button("▶ Chạy", type="primary", disabled=not (sel_models and sel_strats and sel_cases)):
    cfg = dict(default_cfg)
    cfg["run"] = {**default_cfg["run"], "models": sel_models, "strategies": sel_strats,
                  "cases": "all" if use_all else sel_cases, "throttle_rpm": int(throttle),
                  "workers": int(workers), "max_retries": int(retries),
                  "run_label": run_label, "batch_probes": bool(batch)}
    cfg["scoring"] = {"fail_threshold": float(fail_thr)}
    try:
        cfg["strategy_params"] = yaml.safe_load(sp_text)
    except Exception:
        pass
    # paths giữ nguyên từ default_cfg (KHÔNG cho sửa trên UI)
    tmp = EXP / ".ui_run_config.yaml"
    yaml.safe_dump(cfg, open(tmp, "w", encoding="utf-8"), allow_unicode=True)
    py = str(ROOT / ".venv" / "Scripts" / "python.exe")
    proc = subprocess.Popen([py, str(EXP / "run.py"), "--config", str(tmp)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            bufsize=1, encoding="utf-8", errors="replace",
                            env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    box = st.empty(); lines = []
    for line in proc.stdout:
        lines.append(line.rstrip()); box.code("\n".join(lines[-45:]))
    proc.wait()
    st.success("Xong! Xem kết quả ở Langfuse, hoặc chạy `run.py --report` để sinh bảng/figure.")
