# Token Usage and Cost Report

- **Requests evaluated:** 500
- **Total model calls:** 4195
- **Total input tokens:** 36,576,453
- **Total output tokens:** 4,211,208
- **Total tokens:** 40,787,661
- **Average tokens per request:** 81,575.3
- **Actual free-tier spend:** $0.0000
- **Estimated equivalent list-price cost:** $9.7656
- **Estimated list-price cost per request:** $0.019531

## Per-Provider and Model Breakdown

| Role | Provider | Model | Calls | Cache Hits | Input Tokens | Output Tokens | Audio (s) | Actual ($) | Est. List ($) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| agent_and_precompute | google | `gemini-3.5-flash-lite` | 245 | 2 | 381,404 | 99,919 | 0.0 | $0.0000 | $0.0586 |
| agent_and_precompute | google | `gemini-3.8-flash` | 6 | 0 | 46,116 | 5,765 | 0.0 | $0.0000 | $0.0104 |
| agent_and_precompute | groq | `openai/gpt-oss-120b` | 39 | 7 | 182,947 | 54,839 | 0.0 | $0.0000 | $0.0695 |
| agent_and_precompute | groq | `qwen/qwen3.8-27b` | 119 | 50 | 424,529 | 16,561 | 0.0 | $0.0000 | $0.0948 |
| agent_and_precompute | groq | `whisper-large-v3-turbo` | 30 | 19 | 0 | 0 | 532.6 | $0.0000 | $0.0059 |
| agent_and_precompute | nim | `nvidia/nemotron-3-ultra-550b-a55b` | 36 | 1 | 87,677 | 33,155 | 0.0 | $0.0000 | $0.0374 |
| agent_and_precompute | nim | `nvidia/nemotron-3.5-lightning-30b-a3b` | 3705 | 2233 | 35,385,549 | 3,967,188 | 0.0 | $0.0000 | $9.4574 |
| agent_and_precompute | openrouter | `nvidia/nemotron-3.5-lightning:free` | 9 | 0 | 45,921 | 21,065 | 0.0 | $0.0000 | $0.0195 |
| evaluator | nim | `nvidia/nemotron-3-ultra-550b-a55b` | 6 | 0 | 22,310 | 12,716 | 0.0 | $0.0000 | $0.0121 |
