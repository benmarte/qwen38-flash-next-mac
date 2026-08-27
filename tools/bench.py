#!/usr/bin/env python3
"""Repeated benchmark reporting mean/stdev, not best-of-N."""
import json, sys, os, urllib.request, statistics

API = os.environ.get("QFN_API", "http://127.0.0.1:9000")
label = sys.argv[1]
src = open(sys.argv[2]).read()
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 5

TASKS = {
    "copy-edit": "Here is a C++ header:\n\n```cpp\n" + src +
                 "\n```\n\nReproduce the ENTIRE file verbatim in a single code block, "
                 "changing only the copyright year to 2026. Output the full file, no commentary.",
    "prose": "Write a detailed explanation of consistent hashing with virtual nodes.",
}

for name, prompt in TASKS.items():
    xs = []
    for r in range(REPS):
        body = json.dumps({"messages": [{"role": "user", "content": prompt}],
                           "max_tokens": 1200, "temperature": 0.0, "top_p": 0.95, "top_k": 20,
                           "chat_template_kwargs": {"enable_thinking": False}}).encode()
        req = urllib.request.Request(API + "/v1/chat/completions", body,
                                     {"Content-Type": "application/json"})
        t = json.load(urllib.request.urlopen(req, timeout=1800))["timings"]
        xs.append(t["predicted_per_second"])
    m = statistics.mean(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    print(f"{label:16s} {name:10s} {m:7.2f} +/- {sd:5.2f} tok/s   "
          f"min {min(xs):7.2f}  max {max(xs):7.2f}  n={REPS}", flush=True)
