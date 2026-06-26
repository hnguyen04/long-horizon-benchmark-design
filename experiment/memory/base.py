"""
memory/base.py — Giao diện chung cho 4 chiến lược memory + vài hàm dùng lại.

Mỗi chiến lược phải cài 3 hàm: reset(), ingest(event), answer(question, schema, ...).
- reset():  xoá trạng thái, gọi đầu mỗi case.
- ingest(): "nuốt" 1 event vào memory (cách lưu tuỳ chiến lược).
- answer(): trả lời 1 câu hỏi, dạng JSON đúng schema. Chiến lược TỰ quyết đưa ảnh nào (nếu có).
"""
from __future__ import annotations
import json, re
from core.types import Event
from models.llm import LLM
from data.loader import load_image


def render_events(events: list[Event]) -> str:
    """Biến danh sách event thành 'transcript' chữ để nhét vào prompt."""
    lines = []
    for e in events:
        step = e.turn_ref[0] if e.turn_ref else None
        sid = f"step {step} ({e.event_id})" if step is not None else e.event_id   # hiện số step để model trích đúng
        tag = f"{e.speaker}/{e.type}"
        extra = ""
        if e.runtime:  # lời gọi công cụ: in tool + ARGS (đầu vào: query/file_path/...) + status + response
            args = e.runtime.get("args")
            args_s = f" args={json.dumps(args, ensure_ascii=False)}" if args else ""
            extra = f" [tool={e.runtime.get('tool')}{args_s} status={e.runtime.get('status')}] -> {e.runtime.get('response','')}"
        if e.media:    # nếu có ảnh thì ghi chú caption
            extra += f" [image: {e.media.get('caption','(no caption)')}]"
        lines.append(f"{sid} ({tag}): {e.content}{extra}")
    return "\n".join(lines)


def parse_json(text: str) -> dict:
    """Bóc JSON OBJECT từ text model trả về (gỡ ```json fences). Luôn trả DICT (hỏng/không-object -> {})."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.MULTILINE).strip()
    obj = None
    try:
        obj = json.loads(t)
    except Exception:
        m = re.search(r"\{.*\}", t, flags=re.DOTALL)   # thử vớt object đầu tiên
        if m:
            try: obj = json.loads(m.group(0))
            except Exception: obj = None
    return obj if isinstance(obj, dict) else {}        # str/list/number -> {} (top-level phải là object)


class MemoryStrategy:
    name = "base"

    def __init__(self, llm: LLM, embed_llm: LLM | None = None, params: dict | None = None,
                 tracer=None, assets_dir=None):
        self.llm: LLM = llm                          # model subject (trả lời)
        self.embed_llm: LLM | None = embed_llm       # model embed (chỉ retrieval cần)
        self.params = params or {}
        self.tracer = tracer
        self.assets_dir = assets_dir                 # để chiến lược tự nạp ảnh khi cần

    def reset(self):
        raise NotImplementedError

    def ingest(self, event: Event):
        raise NotImplementedError

    def answer(self, question, answer_schema, lang="en") -> dict:
        raise NotImplementedError

    def _event_images(self, events: list[Event]) -> list[bytes]:
        """Bytes ảnh của các event mà chiến lược ĐANG THẤY (chỉ event có asset_path)."""
        out = []
        for e in events:
            if self.assets_dir and e.media and e.media.get("asset_path"):
                b = load_image(self.assets_dir, e.media["asset_path"])
                if b:
                    out.append(b)
        return out

    # tiện ích: ghép context + câu hỏi -> ép model trả JSON đúng schema
    def _ask_json(self, context: str, question: str, answer_schema: dict, images=None) -> dict:
        system = (
            "Bạn là trợ lý trả lời dựa HOÀN TOÀN vào bối cảnh được cho. "
            "Chỉ trả về MỘT object JSON đúng theo schema yêu cầu, không thêm giải thích. "
            "Nếu không biết, vẫn trả JSON với giá trị rỗng/đoán hợp lý."
        )
        prompt = (
            f"# Bối cảnh (những gì bạn nhớ được):\n{context}\n\n"
            f"# Câu hỏi:\n{question}\n\n"
            f"# Trả lời đúng JSON schema này (chỉ JSON):\n{json.dumps(answer_schema, ensure_ascii=False)}"
        )
        resp = self.llm.generate(prompt, images=images, system=system, json_mode=True)
        return parse_json(resp.text)
