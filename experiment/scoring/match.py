"""
scoring/match.py — Chấm 1 field (1 "step"): so câu trả lời với đáp án đúng theo kiểu match.

4 kiểu match:
  - exact        : so chuỗi chính xác (sau chuẩn hoá). 0 lời gọi LLM.
  - set_exact    : đáp án là danh sách id/danh từ riêng; chấm theo phần tử, khớp exact. 0 call.
  - semantic     : so NGHĨA (vd "kỹ sư phần mềm" ~ "software engineer") → cần LLM-judge. 1 call.
  - set_semantic : danh sách free-text; mỗi phần tử khớp nghĩa → cần judge. 1 call (gộp).

exact/set_exact chấm LOCAL (không tốn API) để tiết kiệm rate-limit.
Mọi kiểu set cho ĐIỂM THÀNH PHẦN: |đúng ∩ gold| / |gold|.
"""
from __future__ import annotations
import re
from core.types import Field


def norm(x) -> str:
    """Chuẩn hoá để so 'exact': về chuỗi, bỏ hoa, gộp khoảng trắng."""
    return re.sub(r"\s+", " ", str(x).strip().lower())


def _num_eq(a, b) -> bool:
    """So 2 giá trị dạng SỐ (vd '25' vs '25.0'). Không phải số -> False."""
    try:
        return abs(float(a) - float(b)) < 1e-9
    except Exception:
        return False


def _as_list(x) -> list:
    """Ép về list (đáp án set đôi khi model trả 1 string thay vì list)."""
    if isinstance(x, list):
        return x
    if x is None:
        return []
    return [x]


def _set_exact(ans, gold) -> float:
    """|{g ∈ gold : có a ∈ ans khớp exact}| / |gold|."""
    G = [norm(g) for g in _as_list(gold)]
    A = [norm(a) for a in _as_list(ans)]
    if not G:
        return 0.0
    hit = sum(1 for g in G if g in A)
    return hit / len(G)


def _contains(ans, gold, keywords=None) -> float:
    """scalar: các keyword BẮT BUỘC phải xuất hiện trong câu trả lời. Graded = |kw có|/|kw cần|.
    keywords rỗng -> dùng [gold] (contains thuần). Vd gold='Minnesota Wolves', keywords=['Wolves']."""
    a = norm(ans)
    req = [norm(k) for k in (keywords or [gold])]
    req = [k for k in req if k]                 # bỏ keyword rỗng
    if not req:
        return 0.0
    return sum(1 for k in req if k in a) / len(req)


def _set_contains(ans, gold) -> float:
    """set: mỗi keyword gold xuất hiện đâu đó trong câu trả lời -> |hit|/|gold|."""
    G = [norm(g) for g in _as_list(gold)]
    joined = " || ".join(norm(a) for a in _as_list(ans))     # gộp mọi phần tử trả lời thành 1 chuỗi
    if not G:
        return 0.0
    return sum(1 for g in G if g and g in joined) / len(G)


def score_field(field: Field, ans_val, gold_val, judge=None, question: str = "") -> float:
    """Trả điểm 1 field ∈ [0,1]. judge=None -> fallback chấm local. question -> ngữ cảnh cho judge."""
    m = field.match
    # edge: gold là set RỖNG (vd "không có ai") -> đáp án đúng phải cũng rỗng
    if m in ("set_exact", "set_contains", "set_semantic") and not _as_list(gold_val):
        return 1.0 if not _as_list(ans_val) else 0.0
    if m == "exact":
        return 1.0 if (norm(ans_val) == norm(gold_val) or _num_eq(ans_val, gold_val)) else 0.0
    if m == "set_exact":
        return _set_exact(ans_val, gold_val)
    if m == "contains":
        return _contains(ans_val, gold_val, field.keywords)
    if m == "set_contains":
        return _set_contains(ans_val, gold_val)
    if m == "semantic":
        if judge is None:
            return 1.0 if norm(ans_val) == norm(gold_val) else 0.0    # fallback khi chưa gắn judge
        return judge.semantic(ans_val, gold_val, question)
    if m == "set_semantic":
        if judge is None:
            return _set_exact(ans_val, gold_val)                      # fallback thô
        return judge.set_semantic(_as_list(ans_val), _as_list(gold_val), question)
    return 1.0 if norm(ans_val) == norm(gold_val) else 0.0            # match lạ -> coi như exact
