# Retrieval Competition

Repository này chạy pipeline inference trong `scripts/infer.sh` và ghi kết quả ra thư mục `results` bên trong container. Khi chạy bằng script Docker, thư mục `output/` ở máy host sẽ được mount vào `/app/results`, nên file kết quả sẽ xuất hiện ở `output/`.

## Yêu cầu

- Docker hoặc Docker Desktop.
- Bash để chạy script, ví dụ Git Bash, WSL, Linux hoặc macOS terminal.
- File `.env` ở thư mục gốc repo, chứa các biến môi trường cần thiết để kết nối Postgres, Qdrant và LLM service.
- Các service phụ thuộc như Postgres, Qdrant, LiteLLM/OpenAI-compatible endpoint phải truy cập được từ bên trong container.

Các biến môi trường quan trọng đang được code sử dụng gồm:

```env
DATABASE_URL=
POSTGRES_OLD_AI_URL=
POSTGRES_OLD_HTPL_URL=
LITELLM_API_KEY=
LITELLM_BASE_URL=
LLM_MODEL_NAME=
QDRANT_HOST_URL=
QDRANT_HOST=
QDRANT_PORT=
QDRANT_GRPC_PORT=
QDRANT_API_KEY=
RESOURCES_DIR=data
```

Nếu các service đang chạy trên máy host, trong `.env` nên dùng `host.docker.internal` thay cho `localhost`, ví dụ `http://host.docker.internal:6333`.

## Chạy inference bằng script

Từ thư mục gốc repo:

```bash
bash scripts/run_infer_container.sh
```

Script sẽ:

1. Build image Docker với tag mặc định `retrieval-competition:latest`.
2. Tạo thư mục `output/` ở máy host nếu chưa có.
3. Chạy container và mount `output/` vào `/app/results`.
4. Chạy lệnh mặc định trong container: `bash scripts/infer.sh`.

Sau khi chạy xong, kết quả nằm ở:

```text
output/predictions.jsonl
```

Nếu bật visualize trong `main.py` hoặc tham số mặc định của script inference, các file visualize cũng sẽ nằm trong `output/`.

## Tùy chỉnh khi chạy

Đổi tên image:

```bash
IMAGE_NAME=my-retrieval:dev bash scripts/run_infer_container.sh
```

Đổi thư mục output ở máy host:

```bash
OUTPUT_DIR=/absolute/path/to/output bash scripts/run_infer_container.sh
```

Dùng file env khác:

```bash
ENV_FILE=/absolute/path/to/.env.production bash scripts/run_infer_container.sh
```

Bỏ qua bước build nếu image đã build sẵn:

```bash
BUILD=0 bash scripts/run_infer_container.sh
```

Có thể kết hợp các biến:

```bash
IMAGE_NAME=retrieval-competition:latest \
OUTPUT_DIR="$(pwd)/output" \
ENV_FILE="$(pwd)/.env" \
bash scripts/run_infer_container.sh
```

## Chạy Docker thủ công

Nếu không dùng script:

```bash
docker build -t retrieval-competition:latest .
mkdir -p output
docker run --rm \
  --env-file .env \
  --volume "$(pwd)/output:/app/results" \
  retrieval-competition:latest
```

## Lệnh inference bên trong container

`scripts/infer.sh` hiện đang chạy:

```bash
uv run python main.py \
    --dataset_path data/private.jsonl \
    --output_dir results \
    --collection_name full_law_document \
    --top_k 40 \
    --threshold 0.1 \
    --max_token 12000 \
    --num_predict 8 \
    --batch_size 1
```

Nếu muốn đổi dataset, `top_k`, threshold hoặc các tham số inference khác, chỉnh trực tiếp trong `scripts/infer.sh` rồi chạy lại script Docker.
