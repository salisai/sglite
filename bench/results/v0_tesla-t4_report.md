**Hardware:** Tesla T4 · float16 · torch 2.15.0+cu132 · CUDA 13.2 · commit `1819e43` (dirty) · 2026-12-14T19:21:26+00:00  
**Model:** Qwen/Qwen2.5-0.5B-Instruct · 494M params · 942 MB of weights · load 4.0 s  
**Correctness:** **PASS** vs Hugging Face `transformers`: `logits   max |diff| = 0.00e+00  (tolerance 0.5 for torch.float16)`; `greedy   32 tokens identical: True`

#### v0: all metrics (median, min–max over 3 timed runs, after 1 warmup run per scenario)

| scenario | prompt → output | TTFT ms | TPOT ms | decode tok/s | prefill tok/s | output tok/s | e2e s | ITL first → last ms | peak MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `short` | 64 → 128 | 26.7 <sub>(26.0–27.0)</sub> | 26.59 <sub>(26.51–26.76)</sub> | 37.6 <sub>(37.4–37.7)</sub> | 2397 | 37.6 | 3.40 <sub>(3.39–3.42)</sub> | 26.69 → 26.75 | 1069 |
| `long_prompt` | 1024 → 128 | 109.8 <sub>(108.8–110.9)</sub> | 133.99 <sub>(133.51–134.29)</sub> | 7.5 <sub>(7.4–7.5)</sub> | 9328 | 7.5 | 17.13 <sub>(17.06–17.17)</sub> | 127.23 → 152.82 | 1629 |
| `long_output` | 64 → 512 | 28.3 <sub>(26.8–35.6)</sub> | 33.72 <sub>(33.59–34.08)</sub> | 29.7 <sub>(29.3–29.8)</sub> | 2262 | 29.7 | 17.27 <sub>(17.19–17.44)</sub> | 35.32 → 56.41 | 1292 |

#### Output fingerprint (greedy, 64 tokens)

> **Prompt:** Explain what a large language model is in three sentences.  
> **v0:** A large language model is a type of artificial intelligence that can generate human-like text, including written and spoken language. These models are designed to understand and generate human language, and they are often used in fields such as natural language processing, machine translation, and chatbots. Large language models can be trained on vast amounts of
