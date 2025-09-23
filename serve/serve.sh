python -m vllm.entrypoints.openai.api_server \
  --model /root/models/Phi-3-mini-4k-instruct \
  --served-model-name Phi-3-mini-4k-instruct \
  --port 8000 \
  --dtype auto \
  --gpu-memory-utilization 0.92