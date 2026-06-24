uv run python main.py \
    --dataset_path data/private.jsonl \
    --output_dir results \
    --collection_name full_law_document \
    --top_k 40 \
    --threshold 0.1 \
    --max_token 12000 \
    --num_predict 8 \
    --batch_size 1