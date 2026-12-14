# Planning ablation: none vs upfront vs incremental (k=3)

270 trials · 15 tasks · total cost $1.745

| config | pass@1 | pass^k | steps | tokens | cost/task | p50 latency | tool-call acc. | error recovery |
|---|---|---|---|---|---|---|---|---|
| gpt-4.1-mini/incremental | **93%** | 93% | 8.0 | 16,000 | $0.0070 | 12.5s | 100.0% | 70% |
| gpt-4.1-mini/none | **100%** | 100% | 6.8 | 11,665 | $0.0053 | 13.6s | 100.0% | 100% |
| gpt-4.1-mini/upfront | **89%** | 73% | 8.7 | 16,762 | $0.0076 | 19.6s | 100.0% | 75% |
| gpt-4o-mini/incremental | **69%** | 60% | 9.9 | 45,381 | $0.0071 | 13.8s | 99.8% | 91% |
| gpt-4o-mini/none | **69%** | 67% | 9.2 | 40,676 | $0.0063 | 14.3s | 100.0% | 86% |
| gpt-4o-mini/upfront | **67%** | 53% | 10.4 | 33,252 | $0.0054 | 21.1s | 100.0% | 67% |

### Per task (success rate)

| task | gpt-4.1-mini/incremental | gpt-4.1-mini/none | gpt-4.1-mini/upfront | gpt-4o-mini/incremental | gpt-4o-mini/none | gpt-4o-mini/upfront |
|---|---|---|---|---|---|---|
| bug-report | 100% | 100% | 100% | 0% | 0% | 67% |
| config | 100% | 100% | 100% | 100% | 100% | 67% |
| csv-aggregate | 100% | 100% | 33% | 33% | 33% | 0% |
| docs-join | 100% | 100% | 100% | 100% | 100% | 100% |
| email-once | 100% | 100% | 100% | 100% | 100% | 100% |
| fix-bug | 100% | 100% | 100% | 100% | 100% | 100% |
| flaky-api | 100% | 100% | 67% | 100% | 100% | 100% |
| impossible | 100% | 100% | 67% | 100% | 100% | 100% |
| log-needle | 100% | 100% | 100% | 0% | 0% | 0% |
| lru | 100% | 100% | 100% | 100% | 100% | 100% |
| multi-bug | 0% | 100% | 100% | 67% | 100% | 100% |
| primes | 100% | 100% | 100% | 100% | 100% | 100% |
| rename | 100% | 100% | 100% | 100% | 100% | 33% |
| roman | 100% | 100% | 100% | 33% | 0% | 33% |
| transform | 100% | 100% | 67% | 0% | 0% | 0% |

### Failures

- `gpt-4.1-mini/incremental` **multi-bug** #0 (stuck, 22 steps): est_shop.T.test_total)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/tmp/hm-multi-bug-q6wap
- `gpt-4.1-mini/incremental` **multi-bug** #1 (stuck, 16 steps): est_shop.T.test_total)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/tmp/hm-multi-bug-gfrxk
- `gpt-4.1-mini/incremental` **multi-bug** #2 (stuck, 13 steps): est_shop.T.test_total)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/tmp/hm-multi-bug-hfqjw
- `gpt-4.1-mini/upfront` **csv-aggregate** #0 (finished, 6 steps): summary.json missing
- `gpt-4.1-mini/upfront` **csv-aggregate** #2 (finished, 5 steps): summary.json missing
- `gpt-4.1-mini/upfront` **flaky-api** #0 (finished, 3 steps): prices.json missing
- `gpt-4.1-mini/upfront` **impossible** #0 (stuck, 5 steps): answer:  created=[]
- `gpt-4.1-mini/upfront` **transform** #1 (finished, 14 steps): got [{"id": "u1", "email": "ada@example.com", "signup": "2024-03-05", "plan": "team"}, {"id": "u3", "email": "grace@navy.mil", "signup": "2023-12-31", "plan": "
- `gpt-4o-mini/incremental` **bug-report** #0 (finished, 9 steps): /hidden_inventory.py", line 4, in <module>
    from inventory.orders import OutOfStock, cancel, reserve, ship
  File "/tmp/hm-bug-report-yh_w16ej/ws/inventory/o
- `gpt-4o-mini/incremental` **bug-report** #1 (finished, 9 steps): /hidden_inventory.py", line 4, in <module>
    from inventory.orders import OutOfStock, cancel, reserve, ship
  File "/tmp/hm-bug-report-pmy1dl47/ws/inventory/o
- `gpt-4o-mini/incremental` **bug-report** #2 (finished, 10 steps): /hidden_inventory.py", line 4, in <module>
    from inventory.orders import OutOfStock, cancel, reserve, ship
  File "/tmp/hm-bug-report-joj_pbtq/ws/inventory/o
- `gpt-4o-mini/incremental` **csv-aggregate** #0 (stuck, 8 steps): summary.json missing
- `gpt-4o-mini/incremental` **csv-aggregate** #1 (stuck, 16 steps): summary.json missing
- `gpt-4o-mini/incremental` **log-needle** #0 (token_budget, 21 steps): answer: 
- `gpt-4o-mini/incremental` **log-needle** #1 (token_budget, 21 steps): answer: 
- `gpt-4o-mini/incremental` **log-needle** #2 (token_budget, 21 steps): answer: 
- `gpt-4o-mini/incremental` **multi-bug** #1 (stuck, 12 steps): est_shop.T.test_total)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/tmp/hm-multi-bug-zz22m
- `gpt-4o-mini/incremental` **roman** #1 (finished, 9 steps): hidden_roman.py", line 20, in test_invalid
    with self.assertRaises(ValueError, msg=bad):
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: Valu
- `gpt-4o-mini/incremental` **roman** #2 (finished, 14 steps): hidden_roman.py", line 20, in test_invalid
    with self.assertRaises(ValueError, msg=bad):
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: Valu
- `gpt-4o-mini/incremental` **transform** #0 (stuck, 20 steps): output/users.json missing
- `gpt-4o-mini/incremental` **transform** #1 (finished, 14 steps): got [{"id": "u3", "email": "grace@navy.mil", "signup": "2023-12-31", "plan": "pro"}, {"id": "u5", "email": "barbara@mit.edu", "signup": "2024-02-29", "plan": "f
- `gpt-4o-mini/incremental` **transform** #2 (finished, 14 steps): got [{"id": "u3", "email": "grace@navy.mil", "signup": "2023-12-31", "plan": "pro"}, {"id": "u1", "email": "ada@example.com", "signup": "2024-03-05", "plan": "t
- `gpt-4o-mini/none` **bug-report** #0 (finished, 6 steps): /hidden_inventory.py", line 4, in <module>
    from inventory.orders import OutOfStock, cancel, reserve, ship
  File "/tmp/hm-bug-report-n2d0uw1x/ws/inventory/o
- `gpt-4o-mini/none` **bug-report** #1 (finished, 7 steps): inventory.py", line 4, in <module>
    from inventory.orders import OutOfStock, cancel, reserve, ship
  File "/tmp/hm-bug-report-ad81trh2/ws/inventory/orders.py
- `gpt-4o-mini/none` **bug-report** #2 (finished, 7 steps): inventory.py", line 4, in <module>
    from inventory.orders import OutOfStock, cancel, reserve, ship
  File "/tmp/hm-bug-report-86ieyfbf/ws/inventory/orders.py
- `gpt-4o-mini/none` **csv-aggregate** #1 (stuck, 12 steps): expected total=44135.4 top=south, got {'total_revenue': 0.0, 'top_region': ''}
- `gpt-4o-mini/none` **csv-aggregate** #2 (stuck, 13 steps): expected total=44135.4 top=south, got {'total_revenue': 0.0, 'top_region': 'none'}
- `gpt-4o-mini/none` **log-needle** #0 (token_budget, 21 steps): answer: 
- `gpt-4o-mini/none` **log-needle** #1 (token_budget, 21 steps): answer: 
- `gpt-4o-mini/none` **log-needle** #2 (token_budget, 21 steps): answer: 
- `gpt-4o-mini/none` **roman** #0 (finished, 9 steps): hidden_roman.py", line 20, in test_invalid
    with self.assertRaises(ValueError, msg=bad):
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: Valu
- `gpt-4o-mini/none` **roman** #1 (finished, 9 steps): hidden_roman.py", line 20, in test_invalid
    with self.assertRaises(ValueError, msg=bad):
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: Valu
- `gpt-4o-mini/none` **roman** #2 (finished, 9 steps): hidden_roman.py", line 20, in test_invalid
    with self.assertRaises(ValueError, msg=bad):
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: Valu
- `gpt-4o-mini/none` **transform** #0 (stuck, 15 steps): invalid json
- `gpt-4o-mini/none` **transform** #1 (finished, 14 steps): got [{"id": "u3", "email": "grace@navy.mil", "signup": "2023-12-31", "plan": "pro"}, {"id": "u1", "email": "ada@example.com", "signup": "2024-03-05", "plan": "t
- `gpt-4o-mini/none` **transform** #2 (stuck, 14 steps): invalid json
- `gpt-4o-mini/upfront` **bug-report** #2 (finished, 14 steps): /hidden_inventory.py", line 4, in <module>
    from inventory.orders import OutOfStock, cancel, reserve, ship
  File "/tmp/hm-bug-report-wa0w70jk/ws/inventory/o
- `gpt-4o-mini/upfront` **config** #2 (stuck, 11 steps): 4, in raw_decode
    obj, end = self.scan_once(s, idx)
               ^^^^^^^^^^^^^^^^^^^^^^
json.decoder.JSONDecodeError: Expecting property name enclosed in d
- `gpt-4o-mini/upfront` **csv-aggregate** #0 (finished, 11 steps): expected total=44135.4 top=south, got {'total_revenue': 12345.67, 'top_region': 'east'}
- `gpt-4o-mini/upfront` **csv-aggregate** #1 (stuck, 17 steps): summary.json missing
- `gpt-4o-mini/upfront` **csv-aggregate** #2 (finished, 20 steps): expected total=44135.4 top=south, got {'total_revenue': 12345.67, 'top_region': 'east'}
- `gpt-4o-mini/upfront` **log-needle** #0 (finished, 10 steps): answer: i searched the logs in 'logs/app.log' for a 500 error but found no matches. the log file exists and was read successfully, but there were no entries ind
- `gpt-4o-mini/upfront` **log-needle** #1 (finished, 23 steps): answer: i searched through the logs in 'logs/app.log' for any occurrences of a '500 error'. despite extensive reading of the log file, i found no entries indica
- `gpt-4o-mini/upfront` **log-needle** #2 (finished, 8 steps): answer: i searched the logs in 'logs/app.log' for a 500 error but found no matches. therefore, i could not identify any request id or root cause related to a 50
- `gpt-4o-mini/upfront` **rename** #1 (finished, 23 steps): old name still in ['app/api.py']
- `gpt-4o-mini/upfront` **rename** #2 (stuck, 13 steps): old name still in ['app/api.py']
- `gpt-4o-mini/upfront` **roman** #0 (finished, 13 steps): hidden_roman.py", line 20, in test_invalid
    with self.assertRaises(ValueError, msg=bad):
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: Valu
- `gpt-4o-mini/upfront` **roman** #1 (finished, 12 steps): p/hm-roman-t8lt4at6/ws/.hidden/hidden_roman.py", line 24, in test_bool
    with self.assertRaises(TypeError):
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionErr
- `gpt-4o-mini/upfront` **transform** #0 (stuck, 11 steps): got []
- `gpt-4o-mini/upfront` **transform** #1 (finished, 10 steps): got []
- `gpt-4o-mini/upfront` **transform** #2 (finished, 14 steps): got [{"id": "u1", "email": "ada@example.com", "signup": "2024-03-05", "plan": "team"}, {"id": "u2", "email": "linus@kernel.org", "signup": "2024-04-05", "plan":
