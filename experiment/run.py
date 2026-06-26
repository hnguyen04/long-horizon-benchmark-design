"""
run.py — Điểm vào.
  python experiment/run.py                                   # CHẠY FULL ma trận (đa luồng + checkpoint/resume)
  python experiment/run.py --case case-001 --strategy all    # debug 1 case
  python experiment/run.py --report                          # tổng hợp metrics + figure/table
"""
from __future__ import annotations
import sys, os, json, argparse, datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from core.config import load_settings
from data.loader import load_one
from models.llm import LLM
from models.judge import Judge
from observability.trace import Tracer
from runner.run_case import run_case
from memory.no_memory import NoMemory
from memory.retrieval import Retrieval
from memory.summary import Summary
from memory.state_update import Update

STRATEGIES = {"no_memory": NoMemory, "retrieval": Retrieval, "summary": Summary, "update": Update}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=None)        # None -> chạy FULL ma trận
    ap.add_argument("--strategy", default="no_memory")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--config", default=None)      # đường dẫn config riêng (UI ghi config tạm)
    args = ap.parse_args()

    st = load_settings(args.config)
    tracer = Tracer()
    # nhãn 1 lần chạy: dùng config.run.run_label nếu có, không thì timestamp -> vào seed trace_id Langfuse
    tracer.run_label = st.run.get("run_label") or datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

    # 1) Tổng hợp kết quả
    if args.report:
        from metrics.report import build_report
        build_report(st, tracer)
        return

    # 2) FULL ma trận (đa luồng + checkpoint)
    if args.case is None:
        from runner.orchestrate import orchestrate
        orchestrate(st, tracer)
        return

    # 3) DEBUG 1 case (tuần tự, không limiter chung)
    rpm, retries = st.run.get("throttle_rpm", 60), st.run.get("max_retries", 8)
    subject_cfg = st.subject_models()[0]
    subject_llm = LLM(subject_cfg, rpm, retries, tracer)
    embed_llm = LLM(st.role("embed"), rpm, retries, tracer)
    judge = Judge(LLM(st.role("judge"), rpm, retries, tracer))
    names = list(STRATEGIES) if args.strategy == "all" else [args.strategy]
    case = load_one(st.abspath("cases_dir") / f"{args.case}.json")
    ts = datetime.datetime.now().isoformat(timespec="seconds")
    out = st.abspath("results_dir") / "runs.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    for name in names:
        strat = STRATEGIES[name](llm=subject_llm, embed_llm=embed_llm,
                                 params=st.strategy_params.get(name, {}),
                                 tracer=tracer, assets_dir=st.abspath("assets_dir"))
        rec = run_case(case, strat, judge, st.fail_threshold, subject_cfg.name, tracer, ts, tracer.run_label)
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
    tracer.info(f"\n[bold green]Đã ghi[/bold green] {out}")
    tracer.flush()


if __name__ == "__main__":
    main()
