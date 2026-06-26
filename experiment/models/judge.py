"""
models/judge.py — LLM-judge chấm các field 'semantic' / 'set_semantic'.

Vì sao cần: 'kỹ sư phần mềm' và 'software engineer' khác chuỗi nhưng CÙNG NGHĨA → so chuỗi
sẽ chấm sai 0 điểm. Judge là 1 model RIÊNG (role=judge) đọc đáp án + gold rồi phán đúng/sai.

MVP: judge tạm = Gemini Flash (cùng key). Khi có OpenAI key -> đổi sang gpt-4o-mini ở config.
Để giảm rate-limit: judge chỉ được gọi cho semantic/set_semantic (exact/set_exact chấm local).
"""
from __future__ import annotations
import json
from models.llm import LLM
from memory.base import parse_json


class Judge:
    def __init__(self, llm: LLM):
        self.llm = llm

    def semantic(self, answer, gold, question: str = "") -> float:
        """Trả 1.0 nếu answer khớp NGHĨA với gold (cho câu hỏi đó), else 0.0."""
        system = (
            "Bạn là giám khảo chấm đáp án theo Ý NGHĨA. match=true nếu CÂU TRẢ LỜI nắm đúng thông tin "
            "CỐT LÕI mà CÂU HỎI yêu cầu (so với ĐÁP ÁN ĐÚNG). "
            "HÃY NỚI TAY: bỏ qua khác biệt ngôn ngữ (Việt/Anh), cách diễn đạt, độ dài, đơn vị viết khác, "
            "và các qualifier ĐÃ HÀM Ý trong câu hỏi (vd câu hỏi đã nói 'mỗi chiều' thì '45 minutes' = '45 phút mỗi chiều'). "
            "Chỉ false khi SAI thông tin cốt lõi hoặc THIẾU phần cốt lõi câu hỏi đòi. "
            'Trả JSON {"match": true|false}.'
        )
        prompt = (
            (f"CÂU HỎI: {question}\n" if question else "")
            + f"ĐÁP ÁN ĐÚNG (gold): {gold}\n"
            + f"CÂU TRẢ LỜI cần chấm: {answer}\n"
            + 'Trả JSON: {"match": true|false}'
        )
        out = parse_json(self.llm.generate(prompt, system=system, json_mode=True).text)
        return 1.0 if out.get("match") is True else 0.0

    def set_semantic(self, answer_list, gold_list, question: str = "") -> float:
        """Mỗi phần tử gold: có phần tử nào trong answer khớp nghĩa không? Trả |khớp|/|gold|."""
        gold_list = list(gold_list or [])
        if not gold_list:
            return 0.0
        system = (
            "Bạn là giám khảo. Cho DANH SÁCH GOLD và DANH SÁCH TRẢ LỜI. Với MỖI phần tử gold, "
            "xác định có phần tử nào trong danh sách trả lời KHỚP NGHĨA không. NỚI TAY: bỏ qua ngôn ngữ, "
            "diễn đạt, độ dài, qualifier đã hàm ý trong câu hỏi. "
            'Trả JSON {"matched": [true/false theo THỨ TỰ gold]} cùng độ dài với gold.'
        )
        prompt = (
            (f"CÂU HỎI: {question}\n" if question else "")
            + f"GOLD ({len(gold_list)} phần tử): {json.dumps(gold_list, ensure_ascii=False)}\n"
            + f"TRẢ LỜI: {json.dumps(list(answer_list or []), ensure_ascii=False)}\n"
            + f'Trả JSON: {{"matched": [...]}} đúng {len(gold_list)} phần tử boolean.'
        )
        out = parse_json(self.llm.generate(prompt, system=system, json_mode=True).text)
        flags = out.get("matched", [])
        hit = sum(1 for i in range(len(gold_list)) if i < len(flags) and flags[i] is True)
        return hit / len(gold_list)
