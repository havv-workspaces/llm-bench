# llm-bench

[English](README.md) · Giấy phép MIT · bản 0.1.x (giai đoạn đầu)

CLI dò phần cứng (CPU, RAM, GPU tuỳ chọn) và benchmark suy luận LLM cục bộ ở nhiều mức lượng tử hoá (tokens/giây, độ trễ token đầu, RAM đỉnh) bằng [llama.cpp](https://github.com/ggml-org/llama.cpp). Kết quả ghi ra `capacity.json` theo schema có `schemaVersion`, kèm khuyến nghị tự tính: số agent chạy song song an toàn trên máy này, và model, quant nên dùng.

`capacity.json` là hợp đồng với hai công cụ khác, chỉ đọc file này: [agentdeck](https://github.com/havv-workspaces/agentdeck) (hiển thị) và [workspaces-mcp](https://github.com/havv-workspaces/workspaces-mcp) (`get_capacity`). llm-bench là bên duy nhất ghi file và là nơi duy nhất định nghĩa schema (`schema/capacity.schema.json`).

## Trạng thái

- Đã có: probe phần cứng, runner llama.cpp (bọc binary `llama-bench`), CLI, schema v1, tính khuyến nghị, tải model có kiểm sha256. Bộ test không cần mạng, không cần model.
- Đã chạy thật trên một máy Windows: chỉ `llm-bench probe` (nhận CPU, RAM, GPU NVIDIA, machine id). Chỉ dò GPU NVIDIA (qua `nvidia-smi`).
- **Chưa kiểm chứng**: chưa chạy benchmark thật với model. Tên trường JSON của `llama-bench` (`n_prompt`, `n_gen`, `avg_ts`, `model_n_params`) chỉ được kiểm bằng mock; cần chạy thật một lần để xác nhận, và các số đo chưa được xác thực cho đến lúc đó. Các ngưỡng khuyến nghị (70% cho `safe`, 85% RAM, 1,2x VRAM, 5 và 10 tokens/s) là mặc định chưa hiệu chỉnh.
- llm-bench không tự tải binary hay model; mọi tải xuống phải gọi tường minh (`llm-bench fetch`).

## Cài đặt

Yêu cầu Python 3.12+ (phụ thuộc runtime: `psutil`, `jsonschema`). Để benchmark model thật cần thêm bản build [llama.cpp](https://github.com/ggml-org/llama.cpp) có binary `llama-bench` và một file model GGUF; llm-bench không cài hai thứ này.

| Hệ điều hành | Lệnh |
|---|---|
| Windows (PowerShell) | `python -m venv .venv; .venv\Scripts\pip install -e ".[dev]"` |
| macOS / Linux | `python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"` |

Cần cài editable (`-e`) vì schema được đọc từ thư mục `schema/` của repo. Kiểm tra: `pytest && ruff check . && black --check .`. Các lệnh dưới đây chạy bằng `.venv\Scripts\llm-bench` (Windows) hoặc `.venv/bin/llm-bench` (macOS/Linux), hoặc kích hoạt venv trước.

## Lệnh

| Lệnh | Việc |
|---|---|
| `llm-bench probe` | In khối `machine` (CPU, RAM, GPU nếu có, machine id đã băm). Không có GPU hay driver thì `gpu: []`, thoát mã 0. |
| `llm-bench run --model M.gguf --quant Q4_K_M` | Đo một model, gộp vào `capacity.json` (cùng model + quant thì thay), tính lại khuyến nghị. |
| `llm-bench show` | Tóm tắt dễ đọc. |
| `llm-bench validate` | Kiểm tra theo schema (thoát mã 1 nếu sai, kể cả major lạ). |
| `llm-bench recommend` | Tính lại khuyến nghị từ kết quả sẵn có và trạng thái máy hiện tại. |
| `llm-bench fetch --url U --sha256 H --dest P` | Tải model tường minh, kiểm sha256 (chỉ https hoặc file URL). |

Cờ thường dùng: `--out` (mặc định `~/.llm-bench/capacity.json`), `--runs`, `--warmup`, `--threads`, `--ctx`, `--n-predict`, `--n-gpu-layers`, `--llama-bench <đường dẫn>`, `--name`, `--params`. Cờ cho khuyến nghị: `--headroom-gib`, `--default-agent-rss-mib`. `--runner fake` cho số giả xác định, không chạy model (để thử luồng).

`run` thoát mã 0 khi trạng thái `ok`, mã 1 khi `error`, `oom` hoặc `skipped` (kết quả vẫn được ghi). `skipped` nghĩa là RAM ước tính cần vượt RAM khả dụng và không yêu cầu GPU layer; binary không được chạy.

Hướng dẫn chạy benchmark thật từng bước (tải llama.cpp prebuilt, tải model GGUF, chạy nhiều mức quant): [docs/usage.md](docs/usage.md).

## Khuyến nghị (`recommendations`)

- `parallelAgents`: số agent song song an toàn (`safe`) và tối đa (`max`), tính từ RAM khả dụng, trừ phần chừa cho hệ điều hành (mặc định: giá trị lớn hơn giữa 2 GiB và 15% RAM), chia cho mức RAM của một tiến trình agent, và bị chặn bởi số nhân CPU. Mức này đo từ các tiến trình `claude`/`node`/`playwright` đang chạy (chỉ theo tên tiến trình, không đọc dòng lệnh); không có thì dùng mặc định cấu hình được và `basis` ghi rõ.
- `models`: với mỗi model, quant lớn nhất vừa RAM/VRAM và đạt ít nhất 10 tokens/s khi sinh; nếu không có thì chọn quant nhanh nhất đạt 5 tokens/s. Công thức nằm ở [docs/usage.md](docs/usage.md).
- Không có ngưỡng compact/clear ở đây: phần đó thuộc agentdeck và plugin session-handoff.

## Cấu trúc

```
src/llm_bench/   probe.py (phần cứng), runner.py (Runner + FakeRunner, thống kê), llama_cpp.py (bọc llama-bench),
                 capacity.py (ghi atomic + validate), recommend.py, fetch.py, cli.py
schema/capacity.schema.json   hợp đồng dữ liệu (schemaVersion semver)
docs/            usage.md (cách chạy, cách đo), schema.md (từng trường, đơn vị, tương thích)
tests/
```

## Quy tắc tương thích

MINOR chỉ thêm trường tuỳ chọn; MAJOR đổi tên, xoá hoặc thêm trường bắt buộc. Reader phải bỏ qua trường lạ và từ chối major không hỗ trợ. Đổi shape ảnh hưởng agentdeck và workspaces-mcp nên cần chủ repo duyệt. Chi tiết: [docs/schema.md](docs/schema.md).

## Quyền riêng tư

Không ghi hostname hay tên người dùng vào `capacity.json`: machine id là 16 ký tự hex đầu của sha256 từ machine GUID; tên model lấy từ tên file (hoặc `--name`), đường dẫn model không được ghi.

## Phát hành

`.github/workflows/version-bump.yml` nâng patch trên `dev` một lần cho mỗi chu kỳ phát hành (`pyproject.toml` và `__version__` cùng lúc); `.github/workflows/release.yml` mỗi ngày tạo GitHub Release nếu version trên `main` chưa có tag.

## Giấy phép

[MIT](LICENSE) © 2026 Vu Van Ha
