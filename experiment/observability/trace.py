"""
observability/trace.py — Hiển thị + GHI LẠI agent chạy (yêu cầu giảng viên: "xem agent đang chạy").

2 tầng:
  1) Console (rich): LUÔN bật — in live từng case/call/điểm ra terminal (screen-share được).
  2) Langfuse (cloud): nếu có LANGFUSE_* trong .env -> MỖI lời gọi LLM = 1 "generation" trên Langfuse
     (input prompt / output / token / latency + metadata case+strategy) -> mở web UI xem lại & FILTER.

Context (case/strategy/model) lưu theo THREAD (threading.local) để chạy ĐA LUỒNG không lẫn metadata.
Mọi thao tác Langfuse bọc try/except -> lỗi telemetry KHÔNG bao giờ làm hỏng experiment.
"""
from __future__ import annotations
import os, threading, contextlib

try:
    from rich.console import Console
    _console = Console()
    def _print(msg): _console.print(msg)
except Exception:
    def _print(msg): print(msg)

_ctx = threading.local()   # per-thread: .case_id / .strategy / .model


class Tracer:
    def __init__(self, enabled_langfuse: bool = True):
        self.lf = None
        self.run_label = ""          # nhãn 1 lần chạy thí nghiệm (set ở run.py) -> vào seed trace_id
        if enabled_langfuse and os.environ.get("LANGFUSE_PUBLIC_KEY"):
            try:
                from langfuse import Langfuse
                self.lf = Langfuse(
                    public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
                    secret_key=os.environ["LANGFUSE_SECRET_KEY"],
                    host=os.environ.get("LANGFUSE_BASE_URL", "https://cloud.langfuse.com"),
                )
                _print("[dim]Langfuse: ON — trace gửi lên cloud (xem ở web UI)[/dim]")
            except Exception as e:
                _print(f"[yellow]Langfuse OFF (lỗi init: {e}). Chỉ console.[/yellow]")

    def set_context(self, case_id, strategy, model):
        """run_case gọi đầu mỗi run -> gắn metadata cho mọi LLM call của thread này."""
        _ctx.case_id, _ctx.strategy, _ctx.model = case_id, strategy, model

    @contextlib.contextmanager
    def run_trace(self, case_id, strategy, model):
        """1 TRACE/run: pin mọi call+probe vào CÙNG trace_id, đặt tên trace 'case|strategy' (để FILTER)."""
        _ctx.trace_id = None
        root = None
        if self.lf:
            try:
                # trace_id DETERMINISTIC từ (case|strategy|model|run_label) -> ổn định, idempotent khi chạy lại
                seed = f"{case_id}|{strategy}|{model}|{self.run_label}"
                tid = self.lf.create_trace_id(seed=seed)
                _ctx.trace_id = tid
                root = self.lf.start_observation(        # root span -> tên này thành TÊN TRACE (để filter)
                    trace_context={"trace_id": tid}, as_type="span",
                    name=f"{case_id}|{strategy}|{model}",
                    metadata={"case_id": case_id, "strategy": strategy, "model": model,
                              "run_label": self.run_label})
            except Exception:
                root = None; _ctx.trace_id = None
        try:
            yield
        finally:
            if root is not None:
                try: root.end()
                except Exception: pass
            _ctx.trace_id = None

    def _tc(self):
        """trace_context để pin observation vào trace của run (nếu có)."""
        tid = getattr(_ctx, "trace_id", None)
        return {"trace_id": tid} if tid else None

    def probe(self, stage_id, capability, question, answer, gold, score, lang=""):
        """1 observation/probe: input=câu hỏi, output={answer, GOLD, score} -> XEM model vs đáp án đúng."""
        if not self.lf:
            return
        try:
            g = self.lf.start_observation(
                trace_context=self._tc(),
                as_type="generation", name=f"probe:{stage_id}",
                input=str(question)[:2000],
                output={"answer": answer, "corrected_output": gold, "score": round(score, 3)},
                metadata={"case_id": getattr(_ctx, "case_id", None),
                          "strategy": getattr(_ctx, "strategy", None),
                          "capability": capability, "lang": lang,
                          "score": round(score, 3), "gold": gold})
            g.end()
        except Exception:
            pass

    def info(self, msg: str):
        _print(msg)

    def case_start(self, case_id, strategy, model):
        _print(f"\n[bold cyan]▶ {case_id}[/bold cyan] strategy=[green]{strategy}[/green] model=[magenta]{model}[/magenta]")

    def llm_call(self, model_id, kind, latency_s, tokens_in, tokens_out, prompt="", output=""):
        _print(f"   [dim]· {kind} ({model_id}) {latency_s:.1f}s in={tokens_in} out={tokens_out}[/dim]")
        if self.lf:
            try:
                meta = {"case_id": getattr(_ctx, "case_id", None),
                        "strategy": getattr(_ctx, "strategy", None),
                        "latency_s": round(latency_s, 2)}
                gen = self.lf.start_observation(
                    trace_context=self._tc(),
                    as_type="generation",
                    name=f"{getattr(_ctx, 'strategy', '?')}:{kind}",
                    input=str(prompt)[:4000], output=str(output)[:4000],
                    metadata=meta, model=model_id,
                    usage_details={"input": tokens_in, "output": tokens_out},
                )
                gen.end()
            except Exception:
                pass   # telemetry lỗi không được làm hỏng experiment

    def case_done(self, case_id, traj, final):
        _print(f"   [bold]= {case_id}[/bold] traj=[yellow]{traj:.2f}[/yellow] final=[yellow]{final:.2f}[/yellow]")

    def flush(self):
        if self.lf:
            try: self.lf.flush()
            except Exception: pass
