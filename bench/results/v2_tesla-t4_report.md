**Hardware:** Tesla T4 · float16 · torch 2.15.0+cu132 · CUDA 13.2 · commit `48bf156` · 2026-12-23T19:20:49+00:00  
**Model:** Qwen/Qwen2.5-0.5B-Instruct · 494M params · 942 MB of weights · load 3.6 s  
**Correctness:** **PASS** vs Hugging Face `transformers`: `logits   max |diff| = 3.28e-01  (tolerance 0.5 for torch.float16)`; `greedy   32 tokens identical: True`

#### v2: all metrics (median, min–max over 3 timed runs, after 1 warmup run per scenario)

| scenario | prompt → output | TTFT ms | TPOT ms | decode tok/s | prefill tok/s | output tok/s | e2e s | ITL first → last ms | peak MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `short` | 64 → 128 | 25.9 <sub>(24.9–26.0)</sub> | 24.47 <sub>(24.15–24.62)</sub> | 40.9 <sub>(40.6–41.4)</sub> | 2469 | 40.9 | 3.13 <sub>(3.09–3.15)</sub> | 24.05 → 24.81 | 962 |
| `long_prompt` | 1024 → 128 | 43.4 <sub>(43.3–43.6)</sub> | 24.51 <sub>(24.43–24.72)</sub> | 40.8 <sub>(40.5–40.9)</sub> | 23572 | 40.6 | 3.16 <sub>(3.15–3.18)</sub> | 25.42 → 24.29 | 998 |
| `long_output` | 64 → 512 | 27.3 <sub>(25.3–27.7)</sub> | 25.39 <sub>(25.02–26.09)</sub> | 39.4 <sub>(38.3–40.0)</sub> | 2344 | 39.4 | 13.00 <sub>(12.81–13.36)</sub> | 25.07 → 23.80 | 967 |

#### All versions on tesla-t4 (speedup = e2e vs v0)

| scenario | version | TTFT ms | TPOT ms | decode tok/s | e2e s | speedup | peak MB |
|---|---|---:|---:|---:|---:|---:|---:|
| `short` | v0 | 26.7 | 26.59 | 37.6 | 3.40 | 1.00x | 1069 |
| `short` | v1 | 27.2 | 26.48 | 37.8 | 3.39 | 1.00x | 978 |
| `short` | v2 | 25.9 | 24.47 | 40.9 | 3.13 | 1.09x | 962 |
| `long_prompt` | v0 | 109.8 | 133.99 | 7.5 | 17.13 | 1.00x | 1629 |
| `long_prompt` | v1 | 105.9 | 25.15 | 39.8 | 3.30 | 5.19x | 1271 |
| `long_prompt` | v2 | 43.4 | 24.51 | 40.8 | 3.16 | 5.43x | 998 |
| `long_output` | v0 | 28.3 | 33.72 | 29.7 | 17.27 | 1.00x | 1292 |
| `long_output` | v1 | 26.2 | 24.80 | 40.3 | 12.70 | 1.36x | 978 |
| `long_output` | v2 | 27.3 | 25.39 | 39.4 | 13.00 | 1.33x | 967 |

#### Output fingerprint (greedy, 64 tokens)

> **Prompt:** Explain what a large language model is in three sentences.  
> **v2:** A large language model is a type of artificial intelligence that can generate human-like text, including written and spoken language. These models are designed to understand and generate human language, and they are often used in fields such as natural language processing, machine translation, and chatbots. Large language models can be trained on vast amounts of

- v1: identical to v0
- v2: identical to v0
