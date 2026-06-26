# experiment/ — Giải thích code (cho người nền Java/JS)

> Tài liệu này giải thích **toàn bộ code D1** trong `experiment/`: kiến trúc, từng file làm gì,
> và một "từ điển" cú pháp Python hay gây khó hiểu khi đến từ Java/JS.
> Phần chấm điểm hiện là **bản tạm (D1)** — D2 sẽ thay bằng LLM-judge.

---

## 1. Bức tranh tổng thể

Harness so sánh **4 chiến lược memory** trên bộ benchmark 40 case. Một lần chạy = đưa 1 *case*
cho 1 *chiến lược* (dùng 1 *model*), rồi chấm điểm theo từng stage.

```
                 đọc cấu hình + dữ liệu                chạy + chấm                ghi kết quả
config.yaml ──► core/config ─┐                ┌─► memory/<strategy> ──┐
   .env ───────────────────►─┤   load_one     │     (no_memory...)    │
benchmark/cases/*.json ─────►─┴─► data/loader ─┴─► runner/run_case ───►├─► results/runs.jsonl
                                                       │   models/llm   │
                                                       │  (gọi Gemini)  │
                                                  observability/trace ──┘ (in console + Langfuse)
```

**Một "run" chạy thế nào** (xem `runner/run_case.py`):
1. `strat.reset()` → `strat.ingest(e)` cho **từng** event trong case (nạp vào memory).
2. Với **mỗi stage**: hỏi 1 câu (`strat.answer`) → chấm (`_score_stage`) → gắn vị trí horizon (`depth_third`).
3. Hỏi **đáp án cuối**, chấm tương tự.
4. Gộp thành `RunRecord`, ghi 1 dòng JSON vào `results/runs.jsonl`.

---

## 2. Bản đồ file

| File | Vai trò | Ví dụ "đối chiếu" Java/JS |
|------|---------|---------------------------|
| `core/types.py` | Các kiểu dữ liệu (Case, Event, Stage, RunRecord...) | DTO / record / interface |
| `core/config.py` | Đọc `config.yaml` + `.env` → `Settings` | config loader |
| `data/loader.py` | Đọc JSON case → object `Case` | JSON deserializer |
| `models/llm.py` | Gọi Gemini (throttle, retry, đếm token) | HTTP client wrapper |
| `observability/trace.py` | In tiến trình ra console + Langfuse | logger / telemetry |
| `memory/base.py` | Interface chung + hàm dùng lại | abstract class |
| `memory/no_memory.py` | 1 chiến lược cụ thể | class implements interface |
| `runner/run_case.py` | Điều phối 1 run + chấm điểm (tạm) | service / orchestrator |
| `run.py` | Điểm vào CLI | `public static void main` |
| `config.yaml` | Cấu hình (model, strategy, tham số) | application.yml |

---

## 3. Giải thích từng file

### `core/types.py` — "hộp đựng dữ liệu"
Dùng `@dataclass`: chỉ cần liệt kê field, Python **tự sinh constructor**. Tương đương Java `record`.
- `Field`: 1 ô đáp án cần chấm (`key`, `match`, `weight`, `critical`, `evidence_events`).
- `Event`: 1 bước trong hội thoại/hành động (toàn bộ event = *horizon*).
- `Stage`: 1 điểm "chốt" để chấm trí nhớ (câu hỏi `probe_*`, đáp án đúng `gold_*`, nhãn lỗi `failure_*`).
- `Case`: cả 1 bài (goal + events + stages + đáp án cuối).
- `StageResult`, `RunRecord`: kết quả sau khi chạy (RunRecord = 1 dòng trong `runs.jsonl`).

> Bẫy hay gặp: muốn field mặc định là list rỗng phải viết `field(default_factory=list)`, **không** viết `= []`
> (vì `= []` sẽ bị chia sẻ chung giữa mọi object — lỗi kinh điển của Python).

### `core/config.py` — đọc cấu hình
- `load_settings()`: `load_dotenv()` nạp `.env` vào biến môi trường → đọc `config.yaml` → gói thành `Settings`.
- `ModelCfg.api_key()`: lấy key **lúc cần** (lazy) từ biến môi trường; thiếu thì báo lỗi rõ ràng.
- `Settings.abspath("cases_dir")`: ghép đường dẫn tương đối với **gốc repo** (tính bằng `Path(__file__).parents[2]`).
- **Bảo mật:** file này không bao giờ in key ra. `.env` còn bị chặn đọc trong `.claude/settings.local.json`.

### `data/loader.py` — JSON → object
- `parse_case(dict)`: "làm phẳng" JSON lồng (vd `task.final_answer.fields`) thành `Case` cho gọn.
- `load_cases(dir, which)`: đọc nhiều case; `which` = `"all"` | `["case-001"]` | `"first:5"`.
- `load_image()`: đọc ảnh ra `bytes` để gửi model vision (D2 dùng nhiều).
- `[_mk_field(f) for f in ...]` là **list comprehension** = `arr.map(...)` của JS.

### `models/llm.py` — gọi model (quan trọng)
- `generate(prompt, images, system, json_mode)`: gọi Gemini, trả `Resp{text, tokens_in, tokens_out, latency_s}`.
- `_throttle()`: tự `sleep` để giữ tối thiểu `60/throttle_rpm` giây giữa 2 call (chống 429).
- vòng `for attempt in range(...)`: **retry tay** — gặp lỗi tạm (429/5xx) thì đợi `2**attempt + jitter` rồi thử lại.
- Bộ đếm `tokens_in/out, latency_s, n_calls` cộng dồn → runner đọc để biết chi phí mỗi run.
- `embed()`: sinh vector (chưa dùng ở D1, để dành retrieval D2).
- **Lazy client:** `genai.Client(...)` chỉ tạo ở lần gọi đầu (`_gemini()`), tránh lỗi thiếu key lúc import.

### `observability/trace.py` — "xem agent chạy"
- Luôn in console (thư viện **rich**, có màu): mỗi case, mỗi call, điểm.
- Nếu có đủ `LANGFUSE_*` trong `.env` → đồng thời gửi trace lên Langfuse Cloud.
- Mọi thao tác Langfuse bọc `try/except: pass` → telemetry lỗi **không bao giờ** làm hỏng experiment.

### `memory/base.py` — interface + hàm chung
- `MemoryStrategy`: lớp cha, 3 hàm bắt buộc override: `reset()`, `ingest(event)`, `answer(...)`.
- `render_events(events)`: biến danh sách event thành "transcript" chữ để nhét vào prompt
  (đây là chỗ quyết định model **nhìn thấy gì**).
- `parse_json(text)`: bóc JSON từ câu trả lời model (gỡ ```json fences, vớt object); hỏng → `{}`.
- `_ask_json(context, question, schema)`: khuôn prompt chung — ép model **chỉ trả JSON** đúng schema.

### `memory/no_memory.py` — baseline
- Chỉ giữ **K event gần nhất** (`buf[-k:]`) → quên thông tin đầu horizon. Cố tình "yếu" để làm mốc so sánh.
- 3 chiến lược còn lại (retrieval/summary/update) sẽ thêm ở **D2**, cùng kế thừa `MemoryStrategy`.

### `runner/run_case.py` — điều phối + chấm (D1 tạm)
- `run_case(...)`: thực hiện đúng 4 bước ở mục 1, trả `RunRecord`.
- `_score_stage`: gộp điểm field theo trọng số; sai field `critical` (điểm < 0.5) → stage **fail** dù điểm trung bình cao.
- `_depth_third`: xếp stage vào 1/3 đầu–giữa–cuối horizon (cho phân tích "consistency theo độ sâu" ở D3).
- ⚠️ `_prov_field_score` đang chấm **tạm** (`semantic` chỉ so chuỗi thô). **D2** thay bằng `scoring/` + LLM-judge.

### `run.py` — điểm vào
- `sys.path.insert(0, ...)`: mẹo để `import core...` chạy khi gọi trực tiếp `python experiment/run.py`.
- Dựng `Tracer` → `LLM` → `strategy` → `run_case` → ghi `runs.jsonl` (mode append, chuẩn bị cho checkpoint D3).
- `STRATEGIES = {"no_memory": NoMemory}`: map tên→class; D2 thêm 3 cái còn lại.

---

## 4. Từ điển cú pháp Python (cho người Java/JS)

| Python | Nghĩa | Tương đương |
|--------|-------|-------------|
| `def f(x): ...` | định nghĩa hàm | `function f(x){}` |
| `self` | tham chiếu instance | `this` (nhưng phải khai báo rõ ở mỗi method) |
| `__init__` | constructor | `constructor()` |
| `x: int = 5` | type hint + default (hint **không** ép kiểu lúc chạy) | `int x = 5` (chỉ để đọc) |
| `None` | rỗng | `null` |
| `d.get("k", default)` | lấy key, thiếu thì default | `d.k ?? default` |
| `[g(x) for x in xs if c(x)]` | list comprehension | `xs.filter(c).map(g)` |
| `xs[-k:]` | k phần tử cuối | `xs.slice(-k)` |
| `f"{a} {b:.2f}"` | f-string (nội suy) | `` `${a} ${b.toFixed(2)}` `` |
| `**d` | bung dict thành tham số tên | spread `{...d}` |
| `@dataclass`, `@property` | decorator | annotation/decorator |
| `try: ... except E as e:` | bắt lỗi | `try{}catch(e){}` |
| `with open(p) as f:` | tự đóng tài nguyên | try-with-resources |
| `raise NotImplementedError` | bắt lớp con override | abstract method |
| `if __name__ == "__main__":` | chạy khi gọi trực tiếp file | `main()` |
| `_name` | quy ước "nội bộ" (không phải private thật) | `private` (mềm) |

---

## 5. Cách chạy

```bash
# (đứng ở GỐC repo, không phải trong experiment/)
# 1) cài deps 1 lần
pip install -r requirements.txt          # hoặc: ./.venv/Scripts/python.exe -m pip install -r requirements.txt

# 2) đặt key trong .env ở gốc repo (xem experiment/.env.example)

# 3) chạy thử 1 case (D1)
set PYTHONIOENCODING=utf-8                # Windows: in tiếng Việt khỏi lỗi
python experiment/run.py --case case-001 --strategy no_memory
```
Kết quả ghi vào `experiment/results/runs.jsonl` (mỗi dòng = 1 run). Console in từng call + điểm.

**Ví dụ output thật (case-001 × no_memory):** `trajectory_score=0.29`, `final=0.75`, `n_calls=8`.
no_memory đúng kiểu "quên": các stage recall ở giữa/cuối horizon fail với `attention_dilution`.

---

## 6. Còn thiếu (làm ở D2/D3)
- **D2:** 3 chiến lược `retrieval` / `summary` / `update`; `scoring/` đầy đủ + `judge.py` (semantic).
- **D3:** `orchestrate.py` (chạy 40×4 + checkpoint/resume); `metrics/` + `report.py` (figure, table); publish HuggingFace.
