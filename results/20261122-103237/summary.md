| system | n | accuracy | acc_quantitative | acc_multi_step | acc_mixed | mean_latency_s | cost_per_query_usd | total_cost_usd | mean_llm_calls |
|---|---|---|---|---|---|---|---|---|---|
| finagent | 20 | 94.1% | 100.0% | 80.0% | 100.0% | 2.40s | $0.0120 | $0.2401 | 0.9 |
| tool_llm_only | 20 | 94.1% | 100.0% | 80.0% | 100.0% | 4.83s | $0.0310 | $0.6197 | 2.05 |

FinAgent routes: {'tool_only': 10, 'tool_llm': 7, 'small_llm': 3} | router accuracy 100.0% | cheap-route share 65.0% | cheap-route accuracy 100.0%
