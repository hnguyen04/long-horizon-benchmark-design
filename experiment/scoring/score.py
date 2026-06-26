"""
scoring/score.py — Gộp điểm: nhiều field -> 1 stage (và -> đáp án cuối).
Thay phần chấm TẠM ở run_case (D1). Dùng match.score_field (có judge cho semantic).

Ba tầng điểm:
  step  = điểm 1 field (match.score_field, ∈ [0,1])
  stage = trung bình CÓ TRỌNG SỐ các field, + luật critical
  case  = (run_case lo) trung bình các stage  +  điểm đáp án cuối
"""
from __future__ import annotations
from core.types import Stage, Case, StageResult
from scoring.match import score_field


# Công thức:
#   field_score[i] = score_field(field[i], answer, gold)        ∈ [0,1]
#   stage_score    = Σ( wᵢ · field_scoreᵢ ) / Σ wᵢ              (trung bình có trọng số)
#   critical_ok    = (mọi field có critical=True đều có scoreᵢ ≥ 0.5)
def _score_fields(fields, answer: dict, gold_answer: dict, judge, question: str = ""):
    """Chấm 1 nhóm field -> (điểm từng field, điểm gộp có trọng số, critical_ok). question -> ngữ cảnh judge."""
    field_scores, total_w, acc, critical_ok = {}, 0.0, 0.0, True
    for f in fields:
        s = score_field(f, answer.get(f.key), gold_answer.get(f.key), judge, question)
        field_scores[f.key] = s
        acc += s * f.weight
        total_w += f.weight
        if f.critical and s < 0.5:        # sai field cốt tử -> hỏng cả stage
            critical_ok = False
    score = acc / total_w if total_w else 0.0
    return field_scores, score, critical_ok


# Công thức:
#   passed  = (stage_score ≥ fail_threshold)  AND  critical_ok
#   failure = stage.failure_if_wrong {root_cause, manifested}   nếu NOT passed (ngược lại None)
def score_stage(stage: Stage, answer: dict, judge, fail_threshold: float,
                depth_third: int = 0) -> StageResult:
    """Chấm 1 stage -> StageResult (kèm nhãn lỗi nếu fail)."""
    field_scores, score, critical_ok = _score_fields(
        stage.gold_fields, answer, stage.gold_answer, judge, stage.probe_question)
    passed = (score >= fail_threshold) and critical_ok
    failure = None if passed else {"root_cause": stage.failure_root_cause,
                                   "manifested": stage.failure_manifested}
    return StageResult(stage_id=stage.stage_id, capability=stage.capability,
                       field_scores=field_scores, stage_score=score, passed=passed,
                       depth_third=depth_third, failure=failure, raw_answer=answer)


# Công thức:
#   final_score = Σ( wᵢ · field_scoreᵢ ) / Σ wᵢ   trên case.final_fields
#   (chấm như stage nhưng KHÔNG có evidence_events; không gắn nhãn failure taxonomy)
def score_final(case: Case, answer: dict, judge, fail_threshold: float) -> StageResult:
    """Chấm ĐÁP ÁN CUỐI (final_answer.fields) -> StageResult id='final'."""
    field_scores, score, critical_ok = _score_fields(
        case.final_fields, answer, case.final_answer, judge, case.goal_text)
    passed = (score >= fail_threshold) and critical_ok
    return StageResult(stage_id="final", capability="final",
                       field_scores=field_scores, stage_score=score, passed=passed,
                       depth_third=2, failure=None, raw_answer=answer)
