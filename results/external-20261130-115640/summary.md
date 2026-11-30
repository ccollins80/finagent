| system | n | accuracy | acc_quantitative | acc_multi_step | acc_mixed | acc_interpretation | mean_latency_s | cost_per_query_usd | total_cost_usd | mean_llm_calls |
|---|---|---|---|---|---|---|---|---|---|---|
| finagent | 160 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 2.21s | $0.0118 | $1.8832 | 0.88 |
| finagent_v2 | 160 | 98.8% | 100.0% | 100.0% | 100.0% | 91.7% | 0.94s | $0.0003 | $0.0463 | 0.87 |
| tool_llm_only | 160 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 4.91s | $0.0311 | $4.9831 | 2.05 |
| small_tool_llm | 160 | 97.5% | 100.0% | 100.0% | 100.0% | 83.3% | 1.98s | $0.0007 | $0.1186 | 2.04 |
| web_llm_only | 20 | 65.0% | 70.0% | 80.0% | 0.0% | 66.7% | 21.42s | $0.1783 | $3.5657 | 1 |
| large_only | 160 | 51.2% | 36.2% | 65.0% | 18.8% | 100.0% | 6.60s | $0.0131 | $2.1006 | 1 |
| small_only | 160 | 31.9% | 13.8% | 45.0% | 0.0% | 91.7% | 3.02s | $0.0003 | $0.0435 | 1 |
| llama2_base | 160 | 8.8% | 1.2% | 22.5% | 0.0% | 16.7% | 6.06s | $0.0006 | $0.0943 | 1 |
| fingpt | 160 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.28s | $0.0000 | $0.0043 | 1 |
| fingpt_qa | 160 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1.39s | $0.0001 | $0.0217 | 1 |
| finrobot | 160 | 35.0% | 27.5% | 30.0% | 0.0% | 91.7% | 5.14s | $0.1011 | $16.1710 | 1 |

FinAgent routes: {'tool_only': 80, 'tool_llm': 56, 'small_llm': 24} | router accuracy 100.0% | cheap-route share 65.0% | cheap-route accuracy 100.0%

Paired comparison vs FinAgent (exact McNemar test, same questions):

| system | paired n | FinAgent acc | system acc | only FinAgent right | only system right | p-value |
|---|---|---|---|---|---|---|
| finagent_v2 | 160 | 100.0% | 98.8% | 2 | 0 | 0.5000 |
| tool_llm_only | 160 | 100.0% | 100.0% | 0 | 0 | 1.0000 |
| small_tool_llm | 160 | 100.0% | 97.5% | 4 | 0 | 0.1250 |
| web_llm_only | 20 | 100.0% | 65.0% | 7 | 0 | 0.0156 |
| large_only | 160 | 100.0% | 51.2% | 78 | 0 | < 0.0001 |
| small_only | 160 | 100.0% | 31.9% | 109 | 0 | < 0.0001 |
| llama2_base | 160 | 100.0% | 8.8% | 146 | 0 | < 0.0001 |
| fingpt | 160 | 100.0% | 0.0% | 160 | 0 | < 0.0001 |
| fingpt_qa | 160 | 100.0% | 0.0% | 160 | 0 | < 0.0001 |
| finrobot | 160 | 100.0% | 35.0% | 104 | 0 | < 0.0001 |

p < 0.05: the accuracy difference is unlikely to be chance. p = 1 with 0/0 discordant pairs means the two systems got exactly the same questions right.
