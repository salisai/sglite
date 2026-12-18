**Hardware:** Tesla T4 · float16 · torch 2.15.0+cu132 · CUDA 13.2 · commit `a4e4734` (dirty) · 2026-12-18T19:27:06+00:00  
**Model:** Qwen/Qwen2.5-0.5B-Instruct · 494M params · 942 MB of weights · load 3.7 s  
**Correctness:** **PASS** vs Hugging Face `transformers`: `logits   max |diff| = 0.00e+00  (tolerance 0.5 for torch.float16)`; `greedy   32 tokens identical: True`

#### v1: all metrics (median, min–max over 3 timed runs, after 1 warmup run per scenario)

| scenario | prompt → output | TTFT ms | TPOT ms | decode tok/s | prefill tok/s | output tok/s | e2e s | ITL first → last ms | peak MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `short` | 64 → 128 | 27.2 <sub>(26.3–30.3)</sub> | 26.48 <sub>(25.50–27.67)</sub> | 37.8 <sub>(36.1–39.2)</sub> | 2349 | 37.7 | 3.39 <sub>(3.26–3.54)</sub> | 26.61 → 25.45 | 978 |
| `long_prompt` | 1024 → 128 | 105.9 <sub>(105.8–106.6)</sub> | 25.15 <sub>(25.03–25.47)</sub> | 39.8 <sub>(39.3–39.9)</sub> | 9667 | 38.8 | 3.30 <sub>(3.29–3.34)</sub> | 26.64 → 25.14 | 1271 |
| `long_output` | 64 → 512 | 26.2 <sub>(25.7–26.7)</sub> | 24.80 <sub>(24.59–25.05)</sub> | 40.3 <sub>(39.9–40.7)</sub> | 2443 | 40.3 | 12.70 <sub>(12.59–12.83)</sub> | 24.99 → 25.40 | 978 |

#### All versions on tesla-t4 (speedup = e2e vs v0)

| scenario | version | TTFT ms | TPOT ms | decode tok/s | e2e s | speedup | peak MB |
|---|---|---:|---:|---:|---:|---:|---:|
| `short` | v0 | 26.7 | 26.59 | 37.6 | 3.40 | 1.00x | 1069 |
| `short` | v1 | 27.2 | 26.48 | 37.8 | 3.39 | 1.00x | 978 |
| `long_prompt` | v0 | 109.8 | 133.99 | 7.5 | 17.13 | 1.00x | 1629 |
| `long_prompt` | v1 | 105.9 | 25.15 | 39.8 | 3.30 | 5.19x | 1271 |
| `long_output` | v0 | 28.3 | 33.72 | 29.7 | 17.27 | 1.00x | 1292 |
| `long_output` | v1 | 26.2 | 24.80 | 40.3 | 12.70 | 1.36x | 978 |

#### Output fingerprint (greedy, 64 tokens)

> **Prompt:** Explain what a large language model is in three sentences.  
> **v1:** A large language model is a type of artificial intelligence that can generate human-like text, including written and spoken language. These models are designed to understand and generate human language, and they are often used in fields such as natural language processing, machine translation, and chatbots. Large language models can be trained on vast amounts of

- v1: identical to v0
