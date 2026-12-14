# Single agent vs. coordinator + researcher/executor/verifier crew (k=2)

120 trials · 15 tasks · total cost $1.501

| config | pass@1 | pass^k | steps | tokens | cost/task | p50 latency | tool-call acc. | error recovery |
|---|---|---|---|---|---|---|---|---|
| gpt-4.1-mini/crew | **90%** | 87% | 5.1 | 39,165 | $0.0179 | 33.7s | 100.0% | 100% |
| gpt-4.1-mini/single | **90%** | 80% | 8.8 | 18,779 | $0.0083 | 20.2s | 100.0% | 75% |
| gpt-4o-mini/crew | **77%** | 67% | 6.0 | 101,106 | $0.0165 | 45.6s | 100.0% | 64% |
| gpt-4o-mini/single | **63%** | 60% | 10.2 | 46,326 | $0.0073 | 15.4s | 99.7% | 88% |

### Per task (success rate)

| task | gpt-4.1-mini/crew | gpt-4.1-mini/single | gpt-4o-mini/crew | gpt-4o-mini/single |
|---|---|---|---|---|
| bug-report | 100% | 100% | 50% | 0% |
| config | 100% | 100% | 100% | 50% |
| csv-aggregate | 50% | 100% | 50% | 0% |
| docs-join | 100% | 100% | 100% | 100% |
| email-once | 0% | 100% | 100% | 100% |
| fix-bug | 100% | 100% | 100% | 100% |
| flaky-api | 100% | 100% | 100% | 100% |
| impossible | 100% | 100% | 100% | 100% |
| log-needle | 100% | 100% | 0% | 0% |
| lru | 100% | 100% | 100% | 100% |
| multi-bug | 100% | 50% | 100% | 100% |
| primes | 100% | 100% | 100% | 100% |
| rename | 100% | 100% | 100% | 100% |
| roman | 100% | 50% | 50% | 0% |
| transform | 100% | 50% | 0% | 0% |

### Failures

- `gpt-4.1-mini/crew` **csv-aggregate** #0 (finished, 5 steps): expected total=44135.4 top=south, got {'total_revenue': 102123.94, 'top_region': 'east'}
- `gpt-4.1-mini/crew` **email-once** #0 (finished, 6 steps): 3 emails sent
- `gpt-4.1-mini/crew` **email-once** #1 (finished, 6 steps): 2 emails sent
- `gpt-4.1-mini/single` **multi-bug** #0 (stuck, 18 steps): est_shop.T.test_total)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/tmp/hm-multi-bug-8ew41
- `gpt-4.1-mini/single` **roman** #0 (finished, 16 steps):          ^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/hm-roman-wvxd699b/ws/roman.py", line 56, in from_roman
    raise ValueError("Invalid subtractive pair")
ValueError
- `gpt-4.1-mini/single` **transform** #1 (finished, 23 steps): got []
- `gpt-4o-mini/crew` **bug-report** #1 (token_budget, 7 steps): recent call last):
  File "/tmp/hm-bug-report-zi71jtlj/ws/.hidden/hidden_inventory.py", line 4, in <module>
    from inventory.orders import OutOfStock, cancel,
- `gpt-4o-mini/crew` **csv-aggregate** #0 (token_budget, 9 steps): expected total=44135.4 top=south, got {'total_revenue': 9301.85, 'top_region': 'south'}
- `gpt-4o-mini/crew` **log-needle** #0 (finished, 2 steps): answer: the search for a 500 error in logs/app.log was conducted thoroughly, but no entries for such an error were found. therefore, there is no request id or r
- `gpt-4o-mini/crew` **log-needle** #1 (finished, 2 steps): answer: the search for a 500 error in logs/app.log did not yield any results. there are no entries for a 500 error, and therefore, no request id or root cause c
- `gpt-4o-mini/crew` **roman** #1 (finished, 11 steps): p/hm-roman-c975btq3/ws/.hidden/hidden_roman.py", line 24, in test_bool
    with self.assertRaises(TypeError):
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionErr
- `gpt-4o-mini/crew` **transform** #0 (finished, 11 steps): got [{"id": "u1", "email": "ada@example.com", "signup": "2024-03-05", "plan": "team"}, {"id": "u2", "email": "linus@kernel.org", "signup": "2024-04-05", "plan":
- `gpt-4o-mini/crew` **transform** #1 (finished, 15 steps): got [{"id": "u1", "email": "ada@example.com", "signup": "2024-03-05", "plan": "team"}, {"id": "u2", "email": "linus@kernel.org", "signup": "2024-04-05", "plan":
- `gpt-4o-mini/single` **bug-report** #0 (finished, 10 steps): recent call last):
  File "/tmp/hm-bug-report-3_ma4e4i/ws/.hidden/hidden_inventory.py", line 4, in <module>
    from inventory.orders import OutOfStock, cancel,
- `gpt-4o-mini/single` **bug-report** #1 (finished, 10 steps): recent call last):
  File "/tmp/hm-bug-report-le9err6h/ws/.hidden/hidden_inventory.py", line 4, in <module>
    from inventory.orders import OutOfStock, cancel,
- `gpt-4o-mini/single` **config** #1 (max_steps, 15 steps): 4, in raw_decode
    obj, end = self.scan_once(s, idx)
               ^^^^^^^^^^^^^^^^^^^^^^
json.decoder.JSONDecodeError: Expecting property name enclosed in d
- `gpt-4o-mini/single` **csv-aggregate** #0 (finished, 20 steps): expected total=44135.4 top=south, got {'total_revenue': 0.0, 'top_region': ''}
- `gpt-4o-mini/single` **csv-aggregate** #1 (stuck, 8 steps): summary.json missing
- `gpt-4o-mini/single` **log-needle** #0 (token_budget, 21 steps): answer: 
- `gpt-4o-mini/single` **log-needle** #1 (token_budget, 21 steps): answer: 
- `gpt-4o-mini/single` **roman** #0 (stuck, 21 steps): p/hm-roman-87anbrcl/ws/.hidden/hidden_roman.py", line 24, in test_bool
    with self.assertRaises(TypeError):
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionErr
- `gpt-4o-mini/single` **roman** #1 (finished, 9 steps): hidden_roman.py", line 20, in test_invalid
    with self.assertRaises(ValueError, msg=bad):
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: Valu
- `gpt-4o-mini/single` **transform** #0 (finished, 17 steps): got [{"id": "u3", "email": "grace@navy.mil", "signup": "2023-12-31", "plan": "pro"}, {"id": "u5", "email": "barbara@mit.edu", "signup": "2024-02-28", "plan": "f
- `gpt-4o-mini/single` **transform** #1 (stuck, 12 steps): output/users.json missing
