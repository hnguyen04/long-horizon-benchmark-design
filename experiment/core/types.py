"""
core/types.py — Các KIỂU DỮ LIỆU dùng xuyên suốt thí nghiệm.

Ghi chú cho người quen Java/JS (Python đọc hơi lạ):
- @dataclass  ~ giống "record" của Java / một class chỉ chứa field (POJO).
    Python tự sinh constructor và __repr__ từ danh sách field bên dưới.
    Ví dụ:  Field(key="species", match="exact")  -> tự có .key, .match
- `key: str`  là "type hint" (gợi ý kiểu). KHÔNG ép buộc lúc chạy, chỉ để dễ đọc + IDE gợi ý.
- `weight: float = 1.0`  -> field có giá trị mặc định (giống default param).
- `field(default_factory=list)` -> mặc định là MỘT list rỗng MỚI cho mỗi object.
    KHÔNG viết `= []` vì list mặc định kiểu đó bị CHIA SẺ giữa mọi object (bẫy kinh điển của Python).
- `dict | None`  -> kiểu "dict HOẶC None" (None ~ null của Java).
- `Any`          -> kiểu bất kỳ (dùng khi field lúc là string, lúc là list, ví dụ language).

Đây chỉ là "hộp đựng dữ liệu". Việc ĐỌC JSON ra các object này nằm ở data/loader.py.
"""
from __future__ import annotations          # cho phép viết `list[str]` trên Python 3.10
from dataclasses import dataclass, field, asdict
from typing import Any


# ---------------------------------------------------------------------------
# 1 field của ground_truth (hoặc final_answer): 1 ô đáp án cần chấm.
# ---------------------------------------------------------------------------
@dataclass
class Field:
    key: str                 # tên ô, ví dụ "species"
    match: str               # cách chấm: "exact" | "semantic" | "set_exact" | "set_semantic"
    weight: float = 1.0      # trọng số khi gộp các field thành điểm stage
    critical: bool = False   # nếu True: sai field này = hỏng cả stage (không cho điểm vớt)
    evidence_events: list[str] = field(default_factory=list)  # event nào chứa bằng chứng (final_answer thì rỗng)
    keywords: list[str] = field(default_factory=list)         # (chỉ match=contains) keyword bắt buộc; rỗng -> dùng [gold]


# ---------------------------------------------------------------------------
# 1 event trong dòng hội thoại/hành động (toàn bộ event = "horizon").
# ---------------------------------------------------------------------------
@dataclass
class Event:
    event_id: str            # "e1", "e2", ...
    type: str                # "message" | "api" | "action"
    speaker: str             # "user" | "agent"
    language: Any            # "en" | "vi" | ["vi","en"] (code-switch)
    modality: str            # "text" | "image" | "multimodal"
    content: str             # nội dung chữ
    media: dict | None = None     # {asset_path, caption, source_url} nếu có ảnh; None nếu text thuần
    runtime: dict | None = None   # {tool, args, response, status} nếu là lời gọi công cụ
    turn_ref: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# 1 stage = 1 điểm "chốt" để chấm trí nhớ tại 1 thời điểm trong trajectory.
# (Đã làm phẳng probe/ground_truth cho gọn — loader sẽ rút từ JSON lồng ra đây.)
# ---------------------------------------------------------------------------
@dataclass
class Stage:
    stage_id: str            # "s1", "s2", ...
    title: str
    capability: str          # recall | causal | state_update | abstraction | constraint_tracking
    covers_events: list[str] # stage này "soi" vào những event nào
    probe_question: str      # câu hỏi đặt cho model
    probe_lang: Any          # ngôn ngữ câu hỏi
    probe_schema: dict       # JSON schema mong đợi của câu trả lời
    gold_answer: dict        # đáp án đúng
    gold_fields: list[Field] # các field cần chấm + cách chấm
    failure_root_cause: str  # nếu fail thì gán nguyên nhân gốc gì (taxonomy G5)
    failure_manifested: str  # ... và biểu hiện lỗi gì
    anchor: dict | None = None


# ---------------------------------------------------------------------------
# 1 case = toàn bộ 1 bài kiểm tra (1 trajectory + nhiều stage + 1 đáp án cuối).
# ---------------------------------------------------------------------------
@dataclass
class Case:
    case_id: str
    source: dict             # {benchmark, orig_id, license}
    meta: dict               # {domain, capabilities, languages, modalities, horizon, ...}
    goal_text: str           # đề bài
    goal_lang: str
    output_schema: dict      # schema cho ĐÁP ÁN CUỐI (final answer)
    constraints: list[str]   # ràng buộc định dạng đáp án cuối
    final_answer: dict       # đáp án cuối đúng
    final_fields: list[Field]
    events: list[Event]
    stages: list[Stage]
    fail_threshold: float = 0.5

    @property
    def horizon(self) -> int:
        """Số event = độ dài horizon. (@property: gọi như thuộc tính: case.horizon, không cần ())"""
        return len(self.events)


# ===========================================================================
# Các kiểu KẾT QUẢ (sinh ra sau khi chạy + chấm).
# ===========================================================================

@dataclass
class StageResult:
    stage_id: str
    capability: str
    field_scores: dict[str, float]   # điểm từng field, ví dụ {"service": 1.0}
    stage_score: float               # điểm gộp của stage (0..1)
    passed: bool                     # đạt ngưỡng và không sai critical?
    depth_third: int                 # 0=đầu / 1=giữa / 2=cuối horizon (cho consistency-by-depth)
    failure: dict | None = None      # {root_cause, manifested} nếu KHÔNG đạt
    raw_answer: dict | None = None    # model trả về gì (giữ để debug)


@dataclass
class RunRecord:
    """1 dòng trong results/runs.jsonl — kết quả của đúng 1 (case × strategy × model)."""
    run_id: str                      # khoá duy nhất: "case-001|no_memory|gemini-flash|<run_label>"
    case_id: str
    strategy: str
    model: str
    run_label: str                   # nhãn pass (để các lần chạy/pass khác nhau không skip lẫn nhau)
    stage_results: list[dict]        # danh sách StageResult đã chuyển thành dict
    trajectory_score: float          # trung bình điểm các stage
    final_score: float               # điểm đáp án cuối
    tokens_in: int = 0
    tokens_out: int = 0
    latency_s: float = 0.0
    n_calls: int = 0
    ts: str = ""                     # mốc thời gian (điền lúc ghi)

    def to_dict(self) -> dict:
        """Chuyển object -> dict thuần để json.dump. (asdict: hàm sẵn của dataclasses)"""
        return asdict(self)
