# Source on H200 after starting the local vLLM servers (embedding, pretrained, instruct).
export EMBED_BASE_URL=http://127.0.0.1:8001/v1
export EMBED_MODEL=Qwen/Qwen3-Embedding-8B
export PRETRAINED_LLM_BASE_URL=http://127.0.0.1:8002/v1
export PRETRAINED_LLM_MODEL=google/gemma-4-31B
export INSTRUCT_LLM_BASE_URL=http://127.0.0.1:8003/v1
export INSTRUCT_LLM_MODEL=google/gemma-4-31B-it
export OPENBLAS_NUM_THREADS=1
