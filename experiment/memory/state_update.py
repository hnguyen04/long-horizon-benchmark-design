"""
memory/state_update.py — Chiến lược Update: giữ 1 memory-state có CẤU TRÚC (JSON), ghi đè khi info đổi.
(Tên file là state_update để khỏi nhầm với từ "update" chung; tên chiến lược vẫn là "update".)

- ingest: gom event; cứ đủ `batch` event thì gọi LLM cập nhật state (ghi đè slot đổi, thêm slot mới).
- answer: cập nhật nốt rồi trả lời từ state JSON hiện tại.
- Lợi thế: trả giá trị MỚI sau khi đổi -> regression thấp (đúng cho state_update).
- Ảnh: state chỉ lưu mô tả chữ (mất pixel) -> image-only trung bình (KHÔNG đính ảnh).
"""
from __future__ import annotations
import json
from core.types import Event
from memory.base import MemoryStrategy, render_events, parse_json


class Update(MemoryStrategy):
    name = "update"

    def reset(self):
        self.state: dict = {}
        self.pending: list[Event] = []
        self.batch = int(self.params.get("batch", 4))

    def ingest(self, event: Event):
        self.pending.append(event)
        if len(self.pending) >= self.batch:      # đủ 'batch' event -> cập nhật state 1 lần
            self._apply()

    def _apply(self):
        """Cập nhật state JSON từ các event pending bằng 1 call LLM."""
        if not self.pending:
            return
        system = ("Bạn duy trì một MEMORY-STATE dạng JSON về tình trạng hiện tại "
                  "(dữ kiện, trạng thái, quyết định). Cho state JSON hiện tại + event mới, "
                  "trả về JSON state CẬP NHẬT: GHI ĐÈ slot khi giá trị thay đổi, THÊM slot mới, "
                  "giữ nguyên phần không liên quan. Chỉ trả JSON state, không giải thích.")
        prompt = (f"# State hiện tại (JSON):\n{json.dumps(self.state, ensure_ascii=False)}\n\n"
                  f"# Event mới:\n{render_events(self.pending)}\n\n"
                  f"# State JSON mới:")
        new = parse_json(self.llm.generate(prompt, system=system, json_mode=True).text)
        if new:
            self.state = new
        self.pending = []

    def answer(self, question, answer_schema, lang="en") -> dict:
        if self.pending:
            self._apply()
        ctx = "Memory-state hiện tại (JSON):\n" + json.dumps(self.state, ensure_ascii=False)
        return self._ask_json(ctx, question, answer_schema)    # KHÔNG đính ảnh
