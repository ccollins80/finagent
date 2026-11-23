> MOCK RUN - pipeline check only. Numbers are not results.

| system | n | accuracy | acc_quantitative | acc_multi_step | acc_mixed | mean_latency_s | cost_per_query_usd | total_cost_usd | mean_llm_calls |
|---|---|---|---|---|---|---|---|---|---|
| finagent | 160 | 58.8% | 100.0% | 0.0% | 0.0% | 0.00s | $0.0029 | $0.4575 | 0.5 |
| large_only | 160 | 0.0% | 0.0% | 0.0% | 0.0% | 0.00s | $0.0038 | $0.6035 | 1 |
| small_only | 160 | 0.0% | 0.0% | 0.0% | 0.0% | 0.00s | $0.0001 | $0.0151 | 1 |
| tool_llm_only | 160 | 58.8% | 100.0% | 0.0% | 0.0% | 0.00s | $0.0133 | $2.1351 | 1.5 |

FinAgent routes: {'tool_only': 80, 'tool_llm': 56, 'small_llm': 24} | router accuracy 100.0% | cheap-route share 65.0% | cheap-route accuracy 100.0%
