# Tóm tắt Paper — Trình bày với thầy

> Đồ án: **Agent Memory and Long-Horizon Consistency in Agentic AI** — Survey + Benchmark + Experiment. Đánh dấu **⭐ CORE** = chỗ nhấn mạnh khi trình bày.

---

## 0. One-liner
Khảo sát + đề xuất **benchmark đánh giá memory & long-horizon consistency** của agent LLM, + thực nghiệm **4 chiến lược bộ nhớ × 4 model**. Đóng góp = **nửa lý thuyết** (taxonomy + failure + gap) + **nửa thực nghiệm** (benchmark + đánh giá).

## 1. Vấn đề & Động lực ⭐
- Agent LLM ngày càng chạy **dài hạn, nhiều phiên** → **memory** là năng lực cốt lõi.
- Không chỉ "nhớ" mà phải **cập nhật nhất quán** (preference đổi, fact lỗi thời).
- **Memory ≠ long-context**: nhồi hết vào prompt KHÔNG đảm bảo dùng đúng thông tin cũ / xử lý mâu thuẫn.
- Benchmark hiện có **không đo được** những điều này một cách thống nhất → cần benchmark mới.

## 2. Bốn câu hỏi nghiên cứu (RQ)
| RQ | Nội dung |
|--|--|
| RQ1 | Taxonomy cơ chế memory của agent |
| RQ2 | Các kiểu thất bại long-horizon |
| RQ3 | Benchmark hiện có đánh giá thế nào, thiếu gì |
| RQ4 | Thiết kế benchmark đo memory-update + long-horizon consistency |

## 3. Bốn đóng góp ⭐
1. **Three-Lens Taxonomy** cho agent memory (RQ1).
2. **Taxonomy thất bại long-horizon** (RQ2).
3. **Gap analysis** 10 benchmark × 7 chiều → 5 gap (RQ3).
4. **Benchmark + thực nghiệm** 4 strategy × 4 model (RQ4).
> Cơ sở: **survey hệ thống 33 paper** (8 survey / 14 benchmark / 11 method).

---

## 4. ⭐ CORE 1 — Three-Lens Taxonomy (RQ1)
Phân biệt ngắn/dài hạn KHÔNG đủ → phân memory theo **3 trục trực giao**:

**① Forms — memory được LƯU TRỮ thế nào (về mặt kỹ thuật):**
- **Token-level**: lưu dạng *text trong cửa sổ ngữ cảnh* (lịch sử hội thoại, prompt, RAG). Đơn giản, minh bạch nhưng bị giới hạn cửa sổ → quên khi dài.
- **Parametric**: lưu *trong trọng số model* (fine-tune, knowledge editing). Hiệu quả lúc suy luận nhưng **khó cập nhật** sau khi train.
- **Latent**: lưu *ngoài, dạng nén/cấu trúc* (vector DB, embedding, knowledge graph). Linh hoạt, hợp suy luận dài hạn.

**② Functions — memory PHỤC VỤ vai trò gì (về mặt chức năng):**
- **Factual**: tri thức tương đối ổn định (fact, sở thích người dùng, tài liệu).
- **Experiential**: kinh nghiệm quá khứ (quỹ đạo, vết dùng tool, thành/bại) → để cải thiện về sau.
- **Working**: trạng thái tạm khi đang suy luận (bước trung gian, output tool, kế hoạch dở).

**③ Dynamics — memory TIẾN HÓA thế nào theo thời gian:**
- **Formation**: biến luồng thô → biểu diễn dùng được (tóm tắt, trích thực thể).
- **Evolution**: cập nhật/sửa/hợp nhất, xử lý mâu thuẫn — **chỗ yếu nhất** của hệ hiện tại (đa số chỉ "append", không sửa).
- **Retrieval**: chọn đúng thông tin liên quan lúc cần dùng.

> Luận điểm: 1 cơ chế = 1 vị trí trên MỖI trục (vd: RAG vector store = **Latent** + **Factual** + **Retrieval**). Hệ thật **trộn nhiều form** (MemGPT, A-Mem).

## 5. ⭐ CORE 2 — Failure Taxonomy (RQ2)
Long-horizon failure = **bài toán ổn định quỹ đạo** (lỗi nhỏ tích lũy → sụp toàn cục), KHÔNG phải lỗi rời rạc.

**3 nguyên nhân gốc (gắn 3 quá trình của agent):**
- **Memory degradation**: mất biểu diễn ổn định của quá khứ (quên, lệch truy hồi).
- **Planning instability**: phân rã kế hoạch sai từ đầu → lan toàn bộ; model không tự sửa được.
- **Execution fragility**: lỗi khi gọi tool/API thật → khuếch đại thành sụp quỹ đạo.

**4 biểu hiện quan sát được:**
- **Stalling**: thất bại sớm (đa số quỹ đạo hỏng trước 30% hoàn thành).
- **Regression**: việc từng làm được lại hỏng khi tác vụ đổi nhẹ.
- **Cascading failure**: 1 lỗi lan qua các bước sau.
- **Attention dilution**: suy giảm khi context dài DÙ có đủ thông tin ("lost in the middle").

**+ lỗi do chính cách đánh giá** (chỉ số thô, horizon ngắn, nhiễm dữ liệu) → che giấu thất bại thật.
> Hệ quả thiết kế: phải **chấm cấp stage** + **gắn nhãn failure** mới định vị được lỗi.

## 6. ⭐ CORE 3 — Gap Analysis (RQ3)
Ma trận **10 benchmark × 7 chiều** (memory-centric, multimodal, multilingual, runtime, step-level, failure...). Đọc ra **5 gap**:
- G1 không có protocol memory thống nhất · G2 thiếu step-level · **G3 thiếu đa ngôn ngữ + đa phương thức** · G4 thiếu runtime thật · **G5 failure phân mảnh**.
- **Trung thực:** WildClawBench (mới) đã có bilingual+multimodal+runtime — NHƯNG **không memory-centric, không failure-taxonomy** → đồ án nhắm đúng **chỗ giao còn trống**.
> **Novelty chính = G3 + G5** (không benchmark nào có).

## 7. ⭐ CORE 4 — Benchmark Design (RQ4)
**Quy mô:** 40 case (15 AMA-Bench + 15 LongMemEval + 10 LoCoMo), **288 stage**, ~1.400 event, **song ngữ VN/EN**, 53 ảnh.

**Schema mỗi case:** `events[]` = dòng sự kiện đầy đủ (tin nhắn, hành động, gọi API...) + `stages[]` = lớp chấm thưa (mỗi stage: 1 câu hỏi *probe* + đáp án chuẩn *ground-truth* + nhãn *failure_if_wrong*).

**5 capability — mỗi stage đo đúng 1 năng lực:**
- **recall**: nhớ lại 1 fact đã nêu, nguyên văn.
- **causal**: nối bằng chứng qua nhiều event (suy luận multi-hop / nhân quả).
- **state_update**: báo giá trị **ĐÃ THAY ĐỔI** giữa quỹ đạo (= đo "memory update").
- **abstraction**: tổng hợp nhiều event thành tóm tắt cấp cao.
- **constraint_tracking**: giữ 1 ràng buộc (vd quy tắc định dạng) suốt horizon rồi áp ở cuối.

**4 chiến lược memory — đều nhận cùng input, khác cách xây "context" đưa cho model:**
- **no-memory**: chỉ K=12 event gần nhất (baseline hay quên).
- **retrieval**: embedding + cosine, lấy top-k event liên quan nhất.
- **summary**: tóm tắt cuộn (gộp lại mỗi 6 event).
- **update**: giữ 1 *memory-state* JSON có cấu trúc, ghi đè field khi info đổi.

**Chấm 3 cấp step→stage→trajectory:**
- **step**: chấm từng *field* của đáp án bằng 1 trong 6 match type (exact / contains / semantic + 3 biến thể set) → điểm [0,1].
- **stage**: trung bình có trọng số các field; *pass* nếu ≥ 0.5 **VÀ** không field `critical` nào sai.
- **trajectory**: trung bình các stage + đáp án cuối → điểm toàn case. (Gộp thêm theo capability + theo độ sâu horizon → định vị lỗi.)

**Novelty:** **G5** (mỗi stage gắn root_cause + manifested → đo *fail theo kiểu gì*) + **G3** (VN/EN + ảnh, có probe **image-only** = đáp án chỉ lấy được từ pixel).

## 8. ⭐ CORE 5 — Thực nghiệm (kết quả)
**4 model × 4 strategy × 40 case = 640 run.** Số THẬT:

| Finding | Nội dung |
|--|--|
| **Cross-model robustness** ⭐ | Thứ hạng `retrieval > update > {summary, no-memory}` **ổn định cả 4 model** → kết luận không phụ thuộc model |
| **retrieval bền nhất** | Thắng mọi capability; ít fail nhất (½ các strategy khác) |
| **Đường cong quên (G2)** ⭐ | no-memory recall theo độ sâu: 0.19→0.45→**0.93** (quên đầu horizon); memory phẳng |
| **Failure đặc trưng (G5)** | attention_dilution áp đảo no-memory/summary; regression ở nén |
| **Update model-dependent** ⭐ | update thắng state_update **chỉ trên model mạnh** (Gemini 0.66>0.65); GPT-4o-mini sụp 0.41 |

> Trajectory tốt nhất: Gemini-flash & Qwen3-32b ~0.65; retrieval ~0.83.

---

## 9. 🎯 Điểm nhấn khi nói với thầy
1. **Đóng góp kép:** lý thuyết (3 taxonomy + gap) **VÀ** thực nghiệm (benchmark + 4-model) — không chỉ survey.
2. **Novelty rõ:** memory-centric ∩ **VN/EN** ∩ multimodal ∩ stage-level ∩ unified failure-taxonomy = **chỗ chưa benchmark nào phủ** (kể cả WildClaw).
3. **Giá trị chẩn đoán:** benchmark báo không chỉ *fail bao nhiêu* mà *fail theo kiểu gì* (stage-level + failure label).
4. **Robustness:** kết luận strategy ổn định qua 4 model độc lập (thay error bar).
5. **Trung thực khoa học:** thừa nhận WildClaw, nêu rõ limitation (single-run, judge-bias).

## 10. Hạn chế (nếu thầy hỏi)
- Single-run mỗi cell → variance (đặc biệt update/summary); chưa có error bar (cần multi-run).
- Judge = LLM (Gemini), chung provider với 1 subject — rủi ro thiên thấp (chấm so gold).
- Quy mô 40 case (chẩn đoán, không phải leaderboard); 1 ngôn ngữ phi-Anh (VN); runtime mô phỏng.

## 11. Hướng phát triển
multi-seed error bar · scale thêm domain/ngôn ngữ/model · parametric memory · live runtime · human baseline + adversarial · release harness.
