#!/usr/bin/env python3
"""Estimate the VRAM and RAM a local LLM needs (Ollama / llama.cpp, GGUF).

    python3 llm_memory.py --params 8.03 --quant q4_k_m --ctx 4096 --kv-kb 128

memory = weights + KV cache + runtime overhead
  weights  = params (billions) * bits per weight / 8          [GB]
  KV cache = KV bytes per token * context length               [GB]
  overhead = about 1 GB on a GPU, about 1.5 GB for CPU and OS  [GB]

If you don't know the model's KV cache size per token, the script guesses
40 * sqrt(params in billions) KB, which is close for current Llama and Qwen
models with grouped-query attention. Read the real value from the model
config: 2 * layers * kv_heads * head_dim * 2 bytes (fp16 cache).
"""
import argparse
import math

BITS = {"q4_k_m": 4.85, "q5_k_m": 5.69, "q6_k": 6.56, "q8_0": 8.5, "fp16": 16.0}
GPU_OVERHEAD_GB = 1.0
CPU_OVERHEAD_GB = 1.5


def estimate(params_b, quant="q4_k_m", ctx=4096, kv_kb=None):
    kv_kb = kv_kb if kv_kb is not None else 40 * math.sqrt(params_b)
    weights = params_b * BITS[quant] / 8
    kv = kv_kb * 1024 * ctx / 1e9
    return {
        "weights_gb": weights,
        "kv_cache_gb": kv,
        "vram_gb": weights + kv + GPU_OVERHEAD_GB,
        "ram_gb": weights + kv + CPU_OVERHEAD_GB,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--params", type=float, required=True, help="parameters in billions, e.g. 8.03")
    p.add_argument("--quant", default="q4_k_m", choices=sorted(BITS))
    p.add_argument("--ctx", type=int, default=4096, help="context length in tokens")
    p.add_argument("--kv-kb", type=float, default=None, help="KV cache per token in KB (fp16)")
    a = p.parse_args()
    r = estimate(a.params, a.quant, a.ctx, a.kv_kb)
    for k, v in r.items():
        print(f"{k:12} {v:6.1f}")


if __name__ == "__main__":
    main()
