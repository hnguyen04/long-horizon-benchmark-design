"""
scoring/failure.py — Định vị stage theo độ sâu horizon (cho phân tích G2: consistency-by-depth).

Nhãn lỗi (root_cause/manifested) đã nằm sẵn trong stage.failure_if_wrong và được score_stage
gắn vào StageResult khi fail — nên ở đây chỉ còn việc tính VỊ TRÍ stage trong horizon.
"""
from __future__ import annotations
from core.types import Stage


# Công thức:
#   pos          = min(index của các evidence_events của stage)   (event bằng chứng SỚM nhất)
#   depth_third  = clamp( floor( pos / (horizon/3) ), 0, 2 )       # 0=đầu, 1=giữa, 2=cuối
def depth_third(stage: Stage, id2idx: dict, horizon: int) -> int:
    """Stage thuộc 1/3 nào của horizon, tính theo event bằng chứng sớm nhất."""
    idxs = [id2idx[e] for f in stage.gold_fields for e in f.evidence_events if e in id2idx]
    if not idxs or horizon <= 0:
        return 0
    pos = min(idxs)
    third = int(pos / (horizon / 3))
    return max(0, min(2, third))
