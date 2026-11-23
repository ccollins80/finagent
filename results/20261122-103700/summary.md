| system | n | accuracy | acc_quantitative | acc_multi_step | acc_mixed | acc_interpretation | mean_latency_s | cost_per_query_usd | total_cost_usd | mean_llm_calls |
|---|---|---|---|---|---|---|---|---|---|---|
| finagent | 160 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 2.21s | $0.0118 | $1.8832 | 0.88 |
| tool_llm_only | 160 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 4.91s | $0.0311 | $4.9831 | 2.05 |
| large_only | 160 | 51.2% | 36.2% | 65.0% | 18.8% | 100.0% | 6.60s | $0.0131 | $2.1006 | 1 |
| small_only | 160 | 31.9% | 13.8% | 45.0% | 0.0% | 91.7% | 3.02s | $0.0003 | $0.0435 | 1 |

FinAgent routes: {'tool_only': 80, 'tool_llm': 56, 'small_llm': 24} | router accuracy 100.0% | cheap-route share 65.0% | cheap-route accuracy 100.0%

Paired comparison vs FinAgent (exact McNemar test, same questions):

| system | paired n | FinAgent acc | system acc | only FinAgent right | only system right | p-value |
|---|---|---|---|---|---|---|
| tool_llm_only | 160 | 100.0% | 100.0% | 0 | 0 | 1.0000 |
| large_only | 160 | 100.0% | 51.2% | 78 | 0 | < 0.0001 |
| small_only | 160 | 100.0% | 31.9% | 109 | 0 | < 0.0001 |

p < 0.05: the accuracy difference is unlikely to be chance. p = 1 with 0/0 discordant pairs means the two systems got exactly the same questions right.
