# CLAUDE.md — llm-bench

> Submodule của workspace `workspaces`. Công nghệ: Python 3.12, psutil, llama.cpp / ONNX Runtime.

# Language (MUST FOLLOW)

- Trả lời user bằng **tiếng Việt** (giải thích, tóm tắt, câu hỏi).
- Code, identifier, đường dẫn, lệnh, commit message, log giữ nguyên tiếng Anh.
- Comment trong code: giữ phong cách sẵn có của file, không dịch comment cũ.
- Lỗi trích từ log/tool: giữ nguyên bản gốc, rồi giải thích bằng tiếng Việt.

# Tooling

- Ưu tiên `rg` thay `grep`.
- Với code đã index bởi GitNexus: dùng `query`/`context`/`impact` thay vì grep tay.

# Behavior Rules (MUST FOLLOW)

1. **Clarify trước khi code** — task mơ hồ, nhiều cách hiểu, hoặc đụng định dạng dữ liệu / hợp đồng giữa các công cụ → hỏi user, KHÔNG tự đoán.
2. **Simplicity first** — giải pháp đơn giản nhất chạy được; tái dùng pattern có sẵn.
3. **Surgical changes** — chỉ sửa tối thiểu, không refactor phần không liên quan.
4. **Define done** — nêu rõ tiêu chí hoàn thành / test case trước khi code.
5. Task lớn: trình bày Understanding → Questions → Approach → Scope, chờ user xác nhận rồi mới code.

# Stack & Conventions

- `schema/capacity.schema.json` là hợp đồng với `agentdeck` và `workspaces-mcp`: đổi tên/shape trường phải hỏi user trước và nâng `schemaVersion`.
- Type hints bắt buộc cho hàm public; format/lint: `ruff check .` và `black .` (line-length 100).
- Test: `pytest`; test không tải mô hình thật (mock runner).
- Mỗi lần đo ghi kèm: tên máy (băm, không ghi hostname thật), CPU/RAM/GPU, phiên bản runtime, tham số chạy, để so sánh được.
- GPU là tuỳ chọn: thiếu GPU/driver thì bỏ qua phần đó, không lỗi.
- Lệnh (dự kiến): `python -m venv .venv`, `pip install -e .[dev]`, `pytest`.

# Git workflow (MANDATORY)

- `git pull` (merge). FORBIDDEN: `git pull --rebase`, `git rebase` trên nhánh dùng chung.
- `git pull` và merge trước khi sửa bất cứ thứ gì.
- `main` là nhánh mặc định/ổn định: KHÔNG commit thẳng, chỉ merge từ `dev`.
- Phát triển hằng ngày trên nhánh `dev`. `feature/*`, `fix/*` là tuỳ chọn cho thay đổi lớn: merge vào `dev` rồi xoá nhánh.
- Trailer `Co-Authored-By` chỉ là tài khoản của người dùng đang làm việc; FORBIDDEN ghi tên model/Claude hay `noreply@anthropic.com`.
- Commit nhiều dòng: dùng `git commit -F <file>`.
- Repo này là submodule: push repo này TRƯỚC, rồi mới bump con trỏ ở repo root `workspaces`.
- Trong submodule luôn `git switch <branch>` trước khi commit (tránh detached HEAD).

# Security

- Không commit secret; dùng `.env` (đã ignore) và cập nhật `.env.example` khi thêm biến.
- Validate mọi input từ ngoài.
