#!/bin/bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
# Use absolute path to python in the env
/home/jingzhe/miniconda3/envs/LLM_MEM/bin/python -m vllm.entrypoints.openai.api_server \
    --model /data/hf_models/Llama-3.3-70B-Instruct \
    --served-model-name llama-3.3-70b \
    --tensor-parallel-size 4 \
    --port 8000 \
    --gpu-memory-utilization 0.95 \
    --max-model-len 32768 \
    --trust-remote-code \
    > vllm_llama3_3.log 2>&1
