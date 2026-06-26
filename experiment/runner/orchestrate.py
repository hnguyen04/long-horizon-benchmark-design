"""
runner/orchestrate.py — Chạy TOÀN BỘ ma trận (case × strategy × model) ĐA LUỒNG + checkpoint/resume.

- Checkpoint: mỗi run xong ghi NGAY 1 dòng vào results/runs.jsonl. Chạy lại -> đọc run_id đã có
  -> BỎ QUA -> tiếp đúng chỗ. Sống sót 503/đứt mạng.
- Đa luồng: ThreadPoolExecutor(workers) — vì bottleneck là I/O (chờ API). Một RateLimiter DÙNG CHUNG
  giữ tổng RPM không vượt tier. Mỗi task có LLM RIÊNG (token counter không bị race).
- Fail-soft: 1 run lỗi -> ghi failed.log -> tiếp tục, KHÔNG sập batch.
"""
from __future__ import annotations
import json, datetime, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from core.config import Settings
from data.loader import load_cases
from models.llm import LLM, RateLimiter
from models.judge import Judge
from observability.trace import Tracer
from runner.run_case import run_case
from memory.no_memory import NoMemory
from memory.retrieval import Retrieval
from memory.summary import Summary
from memory.state_update import Update

STRATEGIES = {"no_memory": NoMemory, "retrieval": Retrieval, "summary": Summary, "update": Update}


def _load_done(path: Path) -> set[str]:
    """Đọc run_id đã hoàn thành từ runs.jsonl (để resume)."""
    if not path.exists():
        return set()
    done = set()
    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            done.add(json.loads(line)["run_id"])
        except Exception:
            pass
    return done


def orchestrate(st: Settings, tracer: Tracer):
    rpm = st.run.get("throttle_rpm", 60)
    retries = st.run.get("max_retries", 8)
    workers = int(st.run.get("workers", 4))
    # NHỊP THEO PROVIDER: subject (vd OpenRouter) KHÔNG bị judge/embed (Gemini) ghìm chung 1 limiter
    # -> mỗi provider chạy tới throttle_rpm RIÊNG (tăng tốc multi-provider mà không tăng rate 1 provider nào).
    providers = {m.provider for m in st.subject_models()} | {st.role("embed").provider, st.role("judge").provider}
    limiters = {p: RateLimiter(rpm) for p in providers}   # pre-build (tránh race tạo key)
    write_lock = threading.Lock()                    # khoá khi ghi file

    cases = load_cases(st.abspath("cases_dir"), st.run.get("cases", "all"))
    out = st.abspath("results_dir") / "runs.jsonl"
    failed = st.abspath("results_dir") / "failed.log"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(out)
    run_label = getattr(tracer, "run_label", "")                   # nhãn pass -> vào run_id (phân biệt pass)

    strat_names = st.run.get("strategies") or st.strategies        # subset (UI) hoặc cả 4
    # danh sách task chưa làm (run_id gồm run_label -> pass khác nhau không skip lẫn)
    tasks = [(m, s, c)
             for m in st.subject_models()
             for s in strat_names
             for c in cases
             if f"{c.case_id}|{s}|{m.name}|{run_label}" not in done]
    total = len(st.subject_models()) * len(strat_names) * len(cases)
    tracer.info(f"[bold]Ma trận {total} run[/bold] | đã xong {len(done)} | còn {len(tasks)} | workers={workers}")

    def do(task):
        mcfg, sname, case = task
        emb_cfg, j_cfg = st.role("embed"), st.role("judge")
        # LLM RIÊNG mỗi task (counter sạch); limiter THEO PROVIDER
        subj = LLM(mcfg, rpm, retries, tracer, rate_limiter=limiters[mcfg.provider])
        emb = LLM(emb_cfg, rpm, retries, tracer, rate_limiter=limiters[emb_cfg.provider])
        jdg = Judge(LLM(j_cfg, rpm, retries, tracer, rate_limiter=limiters[j_cfg.provider]))
        strat = STRATEGIES[sname](llm=subj, embed_llm=emb,
                                  params=st.strategy_params.get(sname, {}),
                                  tracer=tracer, assets_dir=st.abspath("assets_dir"))
        ts = datetime.datetime.now().isoformat(timespec="seconds")
        rec = run_case(case, strat, jdg, st.fail_threshold, mcfg.name, tracer, ts, run_label)
        with write_lock:
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
        return rec

    n_ok = n_fail = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(do, t): t for t in tasks}
        for fut in as_completed(futs):
            mcfg, sname, case = futs[fut]
            rid = f"{case.case_id}|{sname}|{mcfg.name}|{run_label}"
            try:
                fut.result()
                n_ok += 1
            except Exception as e:                   # FAIL-SOFT
                n_fail += 1
                tracer.info(f"   [red]FAIL {rid}: {e}[/red]")
                with write_lock:
                    with failed.open("a", encoding="utf-8") as f:
                        f.write(f"{datetime.datetime.now().isoformat()}\t{rid}\t{e}\n")

    tracer.info(f"[bold green]Hoàn tất[/bold green] phiên này: {n_ok} ok, {n_fail} fail | tổng đã có {len(done)+n_ok}/{total} -> {out}")
    if n_fail:
        tracer.info(f"[yellow]Có {n_fail} run lỗi (xem failed.log). Chạy lại lệnh để retry các run còn thiếu.[/yellow]")
    tracer.flush()
