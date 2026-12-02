# llm-bench

CLI đo phần cứng và benchmark suy luận LLM cục bộ (tokens/giây, RAM đỉnh, độ trễ theo mô hình × mức lượng tử hoá), ghi kết quả ra `capacity.json`.

> Trạng thái: probe, runner llama.cpp (mock-tested), CLI và schema v1 đã có; chưa chạy benchmark thật. Cách dùng: [docs/usage.md](docs/usage.md), schema: [docs/schema.md](docs/schema.md). Kiến trúc tổng thể nằm ở README của repo `workspaces`.

## Cấu trúc

```
src/llm_bench/              probe phần cứng, runner (llama.cpp / ONNX), ghi capacity.json
schema/capacity.schema.json hợp đồng dữ liệu cho agentdeck và workspaces-mcp
tests/
```

## Ghi chú

Máy không có GPU vẫn đo được CPU và RAM; GPU là phần tuỳ chọn.

## Giấy phép

Chỉ dùng cá nhân, bảo lưu mọi quyền (xem LICENSE).
