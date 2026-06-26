"""
runner/run_case.py — Chạy đúng 1 (case × strategy) và trả về RunRecord.

Đường ống: reset -> ingest mọi event -> hỏi từng probe -> chấm (scoring/ + judge)
           -> hỏi đáp án cuối -> gộp điểm -> RunRecord.
Ảnh do CHÍNH chiến lược tự đính (xem MemoryStrategy._event_images) -> không cần truyền ở đây.
Observability: bọc cả run trong tracer.run_trace (1 trace 'case|strategy') + log từng probe (answer vs gold).
"""
from __future__ import annotations
import contextlib
from core.types import Case, StageResult, RunRecord
from memory.base import MemoryStrategy
from models.judge import Judge
from observability.trace import Tracer
from scoring.score import score_stage, score_final
from scoring.failure import depth_third


def run_case(case: Case, strat: MemoryStrategy, judge: Judge | None,
             fail_threshold: float, model_name: str, tracer: Tracer | None = None,
             timestamp: str = "", run_label: str = "") -> RunRecord:
    if tracer:
        tracer.set_context(case.case_id, strat.name, model_name)   # metadata cho LLM call (theo thread)
        tracer.case_start(case.case_id, strat.name, model_name)
    strat.llm.reset_counters()                      # đếm token/latency RIÊNG cho run này (model subject)

    # 1 trace/run trên Langfuse (mọi call + probe lồng vào, filter theo 'case|strategy')
    span = tracer.run_trace(case.case_id, strat.name, model_name) if tracer else contextlib.nullcontext()
    with span:
        # 1) ingest toàn bộ event vào memory
        strat.reset()
        for e in case.events:
            strat.ingest(e)

        id2idx = {e.event_id: i for i, e in enumerate(case.events)}   # map event_id -> vị trí

        # 2) hỏi từng probe (per-probe) rồi chấm bằng scoring/ + judge
        stage_results: list[StageResult] = []
        for stage in case.stages:
            ans = strat.answer(stage.probe_question, stage.probe_schema, stage.probe_lang)
            sr = score_stage(stage, ans, judge, fail_threshold,
                             depth_third(stage, id2idx, case.horizon))
            if tracer:
                tracer.probe(stage.stage_id, stage.capability, stage.probe_question,
                             ans, stage.gold_answer, sr.stage_score, stage.probe_lang)
            stage_results.append(sr)

        # 3) hỏi đáp án cuối + chấm
        final_q = (f"Đề bài: {case.goal_text}\n"
                   f"Ràng buộc định dạng: {case.constraints}\n"
                   f"Hãy đưa đáp án cuối cùng đúng JSON schema.")
        final_ans = strat.answer(final_q, case.output_schema, case.goal_lang)
        final_sr = score_final(case, final_ans, judge, fail_threshold)
        if tracer:
            tracer.probe("final", "final", final_q, final_ans, case.final_answer, final_sr.stage_score)

        # 4) gộp điểm
        traj = sum(s.stage_score for s in stage_results) / len(stage_results) if stage_results else 0.0
        final_score = final_sr.stage_score
    if tracer:
        tracer.case_done(case.case_id, traj, final_score)

    return RunRecord(
        run_id=f"{case.case_id}|{strat.name}|{model_name}|{run_label}",
        case_id=case.case_id, strategy=strat.name, model=model_name, run_label=run_label,
        stage_results=[vars(s) for s in stage_results],
        trajectory_score=traj, final_score=final_score,
        tokens_in=strat.llm.tokens_in, tokens_out=strat.llm.tokens_out,
        latency_s=strat.llm.latency_s, n_calls=strat.llm.n_calls, ts=timestamp,
    )
