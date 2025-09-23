python -m vllm.entrypoints.openai.api_server \
  --model /root/models/deepseek-llm-7b-chat \
  --served-model-name deepseek-llm-7b-chat \
  --port 8000 \
  --dtype auto \
  --gpu-memory-utilization 0.92