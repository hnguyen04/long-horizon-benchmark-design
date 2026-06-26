"""
models/llm.py — Lớp gọi model. Hiện hỗ trợ Gemini (google-genai).
(OpenAI/OpenRouter dùng chung interface này, thêm sau — chỉ khác cách tạo client.)

Tính năng:
  - generate(): sinh text (có thể kèm ảnh, có thể ép JSON).
  - embed():    sinh vector (cho retrieval, D2).
  - throttle:   tự ngủ để không vượt quá throttle_rpm request/phút.
  - retry:      gặp 429 / 5xx thì thử lại (exponential backoff).
  - đếm:        cộng dồn token + latency + số call để runner đo chi phí mỗi run.
"""
from __future__ import annotations
import time, random, threading
from dataclasses import dataclass
from core.config import ModelCfg


@dataclass
class Resp:
    text: str
    tokens_in: int
    tokens_out: int
    latency_s: float


class RateLimiter:
    """Giới hạn TỐC ĐỘ TOÀN CỤC: >= min_interval giây giữa 2 call, chia sẻ giữa MỌI thread/LLM.
    Khi chạy đa luồng, truyền 1 RateLimiter chung cho tất cả LLM để tổng RPM không vượt tier."""
    def __init__(self, rpm: int):
        self.min_interval = 60.0 / max(rpm, 1)
        self._lock = threading.Lock()
        self._last = 0.0

    def acquire(self):
        with self._lock:                                  # giữ lock khi ngủ -> các call xếp hàng đều
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()


def _is_retryable(exc: Exception) -> bool:
    """Lỗi tạm thời (đáng thử lại): rate-limit, 5xx, VÀ lỗi mạng/DNS/SSL chập chờn."""
    s = str(exc).lower()
    return any(k in s for k in [
        "429", "resource_exhausted", "rate", "unavailable", "500", "502", "503", "504",
        "deadline", "timeout",
        # lỗi kết nối tạm thời (hay gặp khi nhiều luồng + mạng chập): cũng nên retry
        "getaddrinfo", "11001", "connection", "connreset", "reset by peer",
        "broken pipe", "ssl", "network", "temporarily", "name resolution",
        "disconnect", "remote", "bad gateway", "overloaded", "incomplete", "read timed out",
    ])


class LLM:
    def __init__(self, cfg: ModelCfg, throttle_rpm: int = 60, max_retries: int = 6, tracer=None,
                 rate_limiter: "RateLimiter | None" = None):
        self.cfg = cfg
        self.max_retries = max_retries
        self.min_interval = 60.0 / max(throttle_rpm, 1)   # giây tối thiểu giữa 2 call (khi KHÔNG có limiter chung)
        self.tracer = tracer
        self.rate_limiter = rate_limiter                  # nếu có -> dùng limiter TOÀN CỤC (đa luồng)
        self._last_call = 0.0
        self._client = None                               # tạo lười (lazy) ở lần dùng đầu
        # bộ đếm cộng dồn (runner đọc để tính chi phí mỗi run)
        self.tokens_in = self.tokens_out = self.n_calls = 0
        self.latency_s = 0.0

    def reset_counters(self):
        self.tokens_in = self.tokens_out = self.n_calls = 0
        self.latency_s = 0.0

    # --- Client (tạo 1 lần, dùng lại) ---
    def _gemini(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=self.cfg.api_key())
        return self._client

    def _openai(self):
        # 1 client OpenAI-compatible dùng chung: OpenAI (base_url None) HOẶC OpenRouter/khác (base_url tùy provider)
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.cfg.api_key(), base_url=self.cfg.base_url or None)
        return self._client

    def _throttle(self):
        if self.rate_limiter:                  # đa luồng: nhịp toàn cục
            self.rate_limiter.acquire()
            return
        gap = time.monotonic() - self._last_call
        if gap < self.min_interval:
            time.sleep(self.min_interval - gap)
        self._last_call = time.monotonic()

    # --- Gọi 1 lần theo provider, trả (text, tokens_in, tokens_out) ---
    def _gemini_call(self, prompt, images, system, json_mode):
        from google.genai import types as gt
        contents = [prompt]
        for img in (images or []):
            contents.append(gt.Part.from_bytes(data=img, mime_type="image/jpeg"))
        config = gt.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json" if json_mode else None,
            thinking_config=gt.ThinkingConfig(thinking_budget=0),   # TẮT thinking: rẻ + nhanh
        )
        r = self._gemini().models.generate_content(model=self.cfg.model_id, contents=contents, config=config)
        um = getattr(r, "usage_metadata", None)
        ti = getattr(um, "prompt_token_count", 0) or 0
        to = (getattr(um, "candidates_token_count", 0) or 0) + (getattr(um, "thoughts_token_count", 0) or 0)
        return r.text or "", ti, to

    def _openai_call(self, prompt, images, system, json_mode):
        import base64
        content = [{"type": "text", "text": prompt}]
        for img in (images or []):                                 # vision: ảnh dạng data-URI base64
            b64 = base64.b64encode(img).decode()
            # detail="low" -> ~2833 token/ảnh (gpt-4o-mini high-detail ~25k token/ảnh: quá đắt + vượt TPM)
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"}})
        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": content}]
        kw = {"model": self.cfg.model_id, "messages": messages}
        if json_mode:
            kw["response_format"] = {"type": "json_object"}
        r = self._openai().chat.completions.create(**kw)
        u = getattr(r, "usage", None)
        ti = getattr(u, "prompt_tokens", 0) or 0
        to = getattr(u, "completion_tokens", 0) or 0
        return (r.choices[0].message.content or ""), ti, to

    # --- API chính: sinh text (throttle + retry + đếm chung; gọi API theo provider) ---
    def generate(self, prompt: str, images: list[bytes] | None = None,
                 system: str | None = None, json_mode: bool = False) -> Resp:
        call = self._gemini_call if self.cfg.provider == "gemini" else self._openai_call
        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            t0 = time.monotonic()
            try:
                text, ti, to = call(prompt, images, system, json_mode)
                dt = time.monotonic() - t0
                self.tokens_in += ti; self.tokens_out += to
                self.latency_s += dt; self.n_calls += 1
                if self.tracer:
                    self.tracer.llm_call(self.cfg.model_id, "generate", dt, ti, to, prompt, text)
                return Resp(text=text, tokens_in=ti, tokens_out=to, latency_s=dt)
            except Exception as e:
                if attempt == self.max_retries or not _is_retryable(e):
                    raise
                wait = min(2 ** attempt, 30) + random.uniform(0, 1)
                if self.tracer:
                    self.tracer.info(f"   [yellow]retry {attempt}/{self.max_retries} sau {wait:.1f}s ({e})[/yellow]")
                time.sleep(wait)

    # --- sinh vector (dùng ở retrieval, D2) ---
    def embed(self, texts: list[str]) -> list[list[float]]:
        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            try:
                r = self._gemini().models.embed_content(model=self.cfg.model_id, contents=texts)
                self.n_calls += 1
                return [e.values for e in r.embeddings]
            except Exception as e:
                if attempt == self.max_retries or not _is_retryable(e):
                    raise
                time.sleep(min(2 ** attempt, 30) + random.uniform(0, 1))
