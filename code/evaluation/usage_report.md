# Token Usage and Cost Report

- **Requests evaluated:** 500
- **Total model calls:** 4088
- **Total input tokens:** 35,809,649
- **Total output tokens:** 4,172,738
- **Total tokens:** 39,982,387
- **Average tokens per request:** 79,964.8
- **Actual free-tier spend:** $0.0000
- **Estimated equivalent list-price cost:** $9.5892
- **Estimated list-price cost per request:** $0.019178

## Per-Provider and Model Breakdown

| Role | Provider | Model | Calls | Cache Hits | Input Tokens | Output Tokens | Audio (s) | Actual ($) | Est. List ($) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| agent_and_precompute | google | `gemini-3.5-flash-lite` | 245 | 2 | 381,404 | 99,919 | 0.0 | $0.0000 | $0.0586 |
| agent_and_precompute | google | `gemini-3.8-flash` | 6 | 0 | 46,116 | 5,765 | 0.0 | $0.0000 | $0.0104 |
| agent_and_precompute | groq | `openai/gpt-oss-120b` | 39 | 7 | 182,947 | 54,839 | 0.0 | $0.0000 | $0.0695 |
| agent_and_precompute | groq | `qwen/qwen3.8-27b` | 119 | 50 | 424,529 | 16,561 | 0.0 | $0.0000 | $0.0948 |
| agent_and_precompute | groq | `whisper-large-v3-turbo` | 30 | 19 | 0 | 0 | 532.6 | $0.0000 | $0.0059 |
| agent_and_precompute | nim | `nvidia/nemotron-3-ultra-550b-a55b` | 25 | 1 | 64,395 | 30,435 | 0.0 | $0.0000 | $0.0311 |
| agent_and_precompute | nim | `nvidia/nemotron-3.5-lightning-30b-a3b` | 3609 | 2233 | 34,642,027 | 3,931,438 | 0.0 | $0.0000 | $9.2873 |
| agent_and_precompute | openrouter | `nvidia/nemotron-3.5-lightning:free` | 9 | 0 | 45,921 | 21,065 | 0.0 | $0.0000 | $0.0195 |
| evaluator | nim | `nvidia/nemotron-3-ultra-550b-a55b` | 6 | 0 | 22,310 | 12,716 | 0.0 | $0.0000 | $0.0121 |
