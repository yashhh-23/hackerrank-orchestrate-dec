# Token Usage and Cost Report

- **Requests evaluated:** 500
- **Total model calls:** 3780
- **Total input tokens:** 33,485,589
- **Total output tokens:** 3,953,785
- **Total tokens:** 37,439,374
- **Average tokens per request:** 74,878.7
- **Actual free-tier spend:** $0.0000
- **Estimated equivalent list-price cost:** $8.9930
- **Estimated list-price cost per request:** $0.017986

## Per-Provider and Model Breakdown

| Role | Provider | Model | Calls | Cache Hits | Input Tokens | Output Tokens | Audio (s) | Actual ($) | Est. List ($) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| agent_and_precompute | google | `gemini-3.5-flash-lite` | 245 | 2 | 381,404 | 99,919 | 0.0 | $0.0000 | $0.0586 |
| agent_and_precompute | google | `gemini-3.8-flash` | 6 | 0 | 46,116 | 5,765 | 0.0 | $0.0000 | $0.0104 |
| agent_and_precompute | groq | `openai/gpt-oss-120b` | 38 | 7 | 175,990 | 53,606 | 0.0 | $0.0000 | $0.0674 |
| agent_and_precompute | groq | `qwen/qwen3.8-27b` | 119 | 50 | 424,529 | 16,561 | 0.0 | $0.0000 | $0.0948 |
| agent_and_precompute | groq | `whisper-large-v3-turbo` | 30 | 19 | 0 | 0 | 532.6 | $0.0000 | $0.0059 |
| agent_and_precompute | nim | `nvidia/nemotron-3-ultra-550b-a55b` | 8 | 1 | 18,010 | 25,413 | 0.0 | $0.0000 | $0.0188 |
| agent_and_precompute | nim | `nvidia/nemotron-3.5-lightning-30b-a3b` | 3319 | 2123 | 32,371,309 | 3,718,740 | 0.0 | $0.0000 | $8.7055 |
| agent_and_precompute | openrouter | `nvidia/nemotron-3.5-lightning:free` | 9 | 0 | 45,921 | 21,065 | 0.0 | $0.0000 | $0.0195 |
| evaluator | nim | `nvidia/nemotron-3-ultra-550b-a55b` | 6 | 0 | 22,310 | 12,716 | 0.0 | $0.0000 | $0.0121 |
