# LLM memory requirements for Ollama models

How much VRAM or RAM a local LLM needs, by model, quantization and context
length, with the formula behind it. Published 2026-12-01 by
[NoctHost](https://nocthost.com). Interactive calculator, with the cloud GPUs
each model fits: https://nocthost.com/tools/llm-memory-calculator

At a 4K context:

| Model | Q4_K_M VRAM | Q8_0 VRAM | Q4_K_M RAM (CPU) |
|---|---|---|---|
| Llama 3.2 3B | 3.4 GB | 4.9 GB | 3.9 GB |
| Qwen 2.5 7B | 5.9 GB | 9.3 GB | 6.4 GB |
| Llama 3.1 8B | 6.4 GB | 10.1 GB | 6.9 GB |
| Qwen 2.5 14B | 10.8 GB | 17.5 GB | 11.3 GB |
| Phi-4 14B | 10.7 GB | 17.4 GB | 11.2 GB |
| Qwen 2.5 32B | 21.9 GB | 36.9 GB | 22.4 GB |
| Llama 3.3 70B | 45.1 GB | 77.3 GB | 45.6 GB |

The context length matters as much as the model. Llama 3.1 8B needs about
0.5 GB for its KV cache at 4K tokens and about 17 GB at 128K, more than the
weights themselves.

## Files

- `data/llm-memory-2026-12-01.csv`: 11 models (Llama, Qwen, DeepSeek R1, Phi-4)
  x 5 quantizations x context 4K / 32K / 128K: weights, KV cache, VRAM and RAM in GB.
- `scripts/llm_memory.py`: the same estimate for any model, no dependencies.

## Formula

```
memory = weights + KV cache + overhead
weights  = parameters (billions) x bits per weight / 8
KV cache = 2 x layers x KV heads x head dim x 2 bytes x context tokens
overhead = about 1 GB on a GPU (CUDA context, buffers), about 1.5 GB on CPU (runtime and OS)
```

Bits per weight are the effective GGUF averages: Q4_K_M 4.85, Q5_K_M 5.69,
Q6_K 6.56, Q8_0 8.5, FP16 16. Q4_K_M weights match the Ollama download sizes
within 5% (Llama 3.1 8B 4.9 GB, Qwen 2.5 14B 9.0 GB, DeepSeek R1 70B 43 GB).
The KV cache assumes an FP16 cache; Ollama with `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`
roughly halves it.

## Limits

- These are estimates, not measurements. Real use adds a little for the
  prompt batch and varies by runtime version.
- A model that does not fit in VRAM still runs with part of it on the CPU,
  just much slower. The numbers here are for a full fit.
- Measured speeds on cloud GPUs are in
  [gpu-llm-speed](https://github.com/DanielChernov7/gpu-llm-speed).

## License

Data CC BY 4.0, script MIT. Please credit "NoctHost, nocthost.com/tools/llm-memory-calculator".
