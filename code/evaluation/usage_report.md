# Token Usage and Cost Report

- **Requests evaluated:** 500
- **Total model calls:** 454
- **Total input tokens:** 1,069,473
- **Total output tokens:** 229,847
- **Total tokens:** 1,299,320
- **Average tokens per request:** 2,598.6
- **Actual free-tier spend:** $0.0000
- **Estimated equivalent list-price cost:** $0.2763
- **Estimated list-price cost per request:** $0.000553

## Per-Provider and Model Breakdown

| Role | Provider | Model | Calls | Cache Hits | Input Tokens | Output Tokens | Audio (s) | Actual ($) | Est. List ($) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| agent_and_precompute | google | `gemini-3.5-flash-lite` | 245 | 2 | 381,404 | 99,919 | 0.0 | $0.0000 | $0.0586 |
| agent_and_precompute | google | `gemini-3.8-flash` | 4 | 0 | 28,577 | 3,863 | 0.0 | $0.0000 | $0.0066 |
| agent_and_precompute | groq | `openai/gpt-oss-120b` | 34 | 7 | 150,567 | 48,326 | 0.0 | $0.0000 | $0.0591 |
| agent_and_precompute | groq | `qwen/qwen3.8-27b` | 117 | 50 | 416,337 | 15,107 | 0.0 | $0.0000 | $0.0923 |
| agent_and_precompute | groq | `whisper-large-v3-turbo` | 30 | 19 | 0 | 0 | 532.6 | $0.0000 | $0.0059 |
| agent_and_precompute | nim | `nvidia/nemotron-3-ultra-550b-a55b` | 8 | 1 | 18,010 | 25,413 | 0.0 | $0.0000 | $0.0188 |
| agent_and_precompute | nim | `nvidia/nemotron-3.5-lightning-30b-a3b` | 1 | 0 | 6,347 | 3,438 | 0.0 | $0.0000 | $0.0033 |
| agent_and_precompute | openrouter | `nvidia/nemotron-3.5-lightning:free` | 9 | 0 | 45,921 | 21,065 | 0.0 | $0.0000 | $0.0195 |
| evaluator | nim | `nvidia/nemotron-3-ultra-550b-a55b` | 6 | 0 | 22,310 | 12,716 | 0.0 | $0.0000 | $0.0121 |
