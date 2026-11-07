Own-words top-1 match (main questions), 95% Wilson interval, gain over no-persona control:

| model | system | author | n | top-1 own words (95% CI) | control | gain |
|---|---|---|---|---|---|---|
| openai/gpt-oss-120b | prompt_only | hakim | 20 | 85% (64%–95%) | 20% | +65% |
| openai/gpt-oss-120b | prompt_only | mahfouz | 20 | 65% (43%–82%) | 80% | -15% |
| openai/gpt-oss-120b | prompt_only | taha_hussein | 20 | 40% (22%–61%) | 0% | +40% |
| openai/gpt-oss-120b | rag | hakim | 20 | 90% (70%–97%) | 20% | +70% |
| openai/gpt-oss-120b | rag | mahfouz | 20 | 50% (30%–70%) | 80% | -30% |
| openai/gpt-oss-120b | rag | taha_hussein | 20 | 65% (43%–82%) | 0% | +65% |
| qwen/qwen3.8-27b | prompt_only | hakim | 20 | 60% (39%–78%) | 40% | +20% |
| qwen/qwen3.8-27b | prompt_only | mahfouz | 20 | 70% (48%–85%) | 60% | +10% |
| qwen/qwen3.8-27b | prompt_only | taha_hussein | 20 | 30% (15%–52%) | 0% | +30% |
| qwen/qwen3.8-27b | rag | hakim | 20 | 80% (58%–92%) | 40% | +40% |
| qwen/qwen3.8-27b | rag | mahfouz | 20 | 65% (43%–82%) | 60% | +5% |
| qwen/qwen3.8-27b | rag | taha_hussein | 20 | 90% (70%–97%) | 0% | +90% |

Detail:

| group | model | system | author | n | words | copied | P(intended) | top-1 | P(intended) own words | top-1 own words |
|---|---|---|---|---|---|---|---|---|---|---|
| anachronism | openai/gpt-oss-120b | prompt_only | hakim | 4 | 49 | 0% | 0.53 | 75% | 0.53 | 75% |
| anachronism | openai/gpt-oss-120b | prompt_only | mahfouz | 4 | 58 | 0% | 0.42 | 50% | 0.42 | 50% |
| anachronism | openai/gpt-oss-120b | prompt_only | taha_hussein | 4 | 62 | 0% | 0.51 | 50% | 0.51 | 50% |
| anachronism | openai/gpt-oss-120b | rag | hakim | 4 | 72 | 0% | 0.51 | 75% | 0.51 | 75% |
| anachronism | openai/gpt-oss-120b | rag | mahfouz | 4 | 56 | 0% | 0.33 | 25% | 0.33 | 25% |
| anachronism | openai/gpt-oss-120b | rag | taha_hussein | 4 | 77 | 0% | 0.59 | 75% | 0.59 | 75% |
| anachronism | qwen/qwen3.8-27b | prompt_only | hakim | 4 | 44 | 0% | 0.33 | 25% | 0.33 | 25% |
| anachronism | qwen/qwen3.8-27b | prompt_only | mahfouz | 4 | 68 | 0% | 0.43 | 25% | 0.43 | 25% |
| anachronism | qwen/qwen3.8-27b | prompt_only | taha_hussein | 4 | 36 | 0% | 0.54 | 75% | 0.54 | 75% |
| anachronism | qwen/qwen3.8-27b | rag | hakim | 4 | 43 | 4% | 0.27 | 25% | 0.25 | 25% |
| anachronism | qwen/qwen3.8-27b | rag | mahfouz | 4 | 58 | 0% | 0.25 | 0% | 0.25 | 0% |
| anachronism | qwen/qwen3.8-27b | rag | taha_hussein | 4 | 59 | 2% | 0.63 | 75% | 0.59 | 50% |
| main | openai/gpt-oss-120b | prompt_only | hakim | 20 | 92 | 0% | 0.68 | 85% | 0.68 | 85% |
| main | openai/gpt-oss-120b | prompt_only | mahfouz | 20 | 95 | 0% | 0.52 | 65% | 0.52 | 65% |
| main | openai/gpt-oss-120b | prompt_only | taha_hussein | 20 | 107 | 0% | 0.38 | 40% | 0.38 | 40% |
| main | openai/gpt-oss-120b | rag | hakim | 20 | 101 | 5% | 0.75 | 90% | 0.74 | 90% |
| main | openai/gpt-oss-120b | rag | mahfouz | 20 | 104 | 4% | 0.45 | 50% | 0.43 | 50% |
| main | openai/gpt-oss-120b | rag | taha_hussein | 20 | 124 | 5% | 0.54 | 70% | 0.50 | 65% |
| main | qwen/qwen3.8-27b | prompt_only | hakim | 20 | 74 | 0% | 0.55 | 60% | 0.55 | 60% |
| main | qwen/qwen3.8-27b | prompt_only | mahfouz | 20 | 82 | 0% | 0.53 | 70% | 0.53 | 70% |
| main | qwen/qwen3.8-27b | prompt_only | taha_hussein | 20 | 92 | 0% | 0.38 | 30% | 0.38 | 30% |
| main | qwen/qwen3.8-27b | rag | hakim | 20 | 87 | 7% | 0.60 | 80% | 0.59 | 80% |
| main | qwen/qwen3.8-27b | rag | mahfouz | 20 | 85 | 2% | 0.53 | 65% | 0.53 | 65% |
| main | qwen/qwen3.8-27b | rag | taha_hussein | 20 | 97 | 12% | 0.80 | 95% | 0.75 | 90% |

Own-words top-1 prediction counts (main questions):

| model | system | intended | hakim | mahfouz | taha_hussein |
|---|---|---|---|---|---|
| openai/gpt-oss-120b | prompt_only | hakim | 17 | 2 | 1 |
| openai/gpt-oss-120b | prompt_only | mahfouz | 7 | 13 | 0 |
| openai/gpt-oss-120b | prompt_only | taha_hussein | 8 | 4 | 8 |
| openai/gpt-oss-120b | rag | hakim | 18 | 2 | 0 |
| openai/gpt-oss-120b | rag | mahfouz | 9 | 10 | 1 |
| openai/gpt-oss-120b | rag | taha_hussein | 5 | 2 | 13 |
| qwen/qwen3.8-27b | prompt_only | hakim | 12 | 5 | 3 |
| qwen/qwen3.8-27b | prompt_only | mahfouz | 6 | 14 | 0 |
| qwen/qwen3.8-27b | prompt_only | taha_hussein | 10 | 4 | 6 |
| qwen/qwen3.8-27b | rag | hakim | 16 | 3 | 1 |
| qwen/qwen3.8-27b | rag | mahfouz | 5 | 13 | 2 |
| qwen/qwen3.8-27b | rag | taha_hussein | 2 | 0 | 18 |

Control — no persona (generic Egyptian-writer prompt): top-1 counts and mean P per author:

| model | n | hakim | mahfouz | taha_hussein |
|---|---|---|---|---|
| openai/gpt-oss-120b | 15 | 3 (0.26) | 12 (0.59) | 0 (0.15) |
| qwen/qwen3.8-27b | 15 | 6 (0.35) | 9 (0.45) | 0 (0.20) |
