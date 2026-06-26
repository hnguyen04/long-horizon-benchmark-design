"""
core/config.py — Đọc config.yaml + .env thành đối tượng Settings dễ dùng.

Luồng:
  load_settings()  ->  nạp .env (chứa API key) vào os.environ
                   ->  đọc config.yaml
                   ->  gói lại thành Settings (có sẵn hàm lấy model theo vai trò).

Lưu ý bảo mật: file này KHÔNG in API key ra đâu cả. python-dotenv chỉ nạp .env vào
biến môi trường; muốn lấy key thì gọi ModelCfg.api_key() ngay lúc cần (lazy).
"""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

# Thư mục gốc repo = đi lên 2 cấp từ file này (experiment/core/config.py -> repo/)
REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ModelCfg:
    """Cấu hình 1 model."""
    name: str
    provider: str            # "gemini" | "openai" | "openrouter"
    model_id: str            # tên model thực, ví dụ "gemini-2.5-flash"
    api_key_env: str         # tên biến môi trường chứa key, ví dụ "GEMINI_API_KEY"
    role: str                # "subject" | "judge" | "embed"
    base_url: str | None = None   # endpoint riêng (OpenRouter); Gemini/OpenAI để None

    def api_key(self) -> str:
        """Lấy API key từ biến môi trường (báo lỗi rõ nếu quên đặt)."""
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(
                f"Thiếu biến môi trường {self.api_key_env}. "
                f"Hãy đặt nó trong file .env ở thư mục gốc repo (xem experiment/.env.example)."
            )
        return key


@dataclass
class Settings:
    models: list[ModelCfg]
    strategies: list[str]
    strategy_params: dict
    run: dict                # {cases, models, throttle_rpm, max_retries, batch_probes}
    fail_threshold: float
    paths: dict              # {cases_dir, assets_dir, results_dir} — đường dẫn tương đối repo root

    # --- tiện ích lấy model theo vai trò ---
    def model_by_name(self, name: str) -> ModelCfg:
        for m in self.models:
            if m.name == name:
                return m
        raise KeyError(f"Không tìm thấy model tên '{name}' trong config.yaml")

    def subject_models(self) -> list[ModelCfg]:
        """Các model bị đánh giá, lọc theo run.models."""
        wanted = self.run.get("models") or [m.name for m in self.models if m.role == "subject"]
        return [self.model_by_name(n) for n in wanted]

    def role(self, role: str) -> ModelCfg:
        """Lấy 1 model theo vai trò 'judge' hoặc 'embed' (lấy cái đầu tiên khớp)."""
        for m in self.models:
            if m.role == role:
                return m
        raise KeyError(f"Không có model nào role='{role}' trong config.yaml")

    # --- đường dẫn tuyệt đối (ghép với repo root) ---
    def abspath(self, key: str) -> Path:
        return REPO_ROOT / self.paths[key]


def load_settings(config_path: str | None = None) -> Settings:
    # 1) Nạp .env -> os.environ (tìm .env ở gốc repo). Không ghi đè biến đã có sẵn.
    load_dotenv(REPO_ROOT / ".env")

    # 2) Đọc config.yaml
    path = Path(config_path) if config_path else (REPO_ROOT / "experiment" / "config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 3) Dựng danh sách ModelCfg. `**m` = bung dict thành tham số tên (giống spread {...} của JS).
    models = [ModelCfg(**m) for m in cfg["models"]]

    return Settings(
        models=models,
        strategies=cfg["strategies"],
        strategy_params=cfg.get("strategy_params", {}),
        run=cfg.get("run", {}),
        fail_threshold=cfg.get("scoring", {}).get("fail_threshold", 0.5),
        paths=cfg["paths"],
    )
