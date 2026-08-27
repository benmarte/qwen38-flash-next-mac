#!/usr/bin/env python3
"""
Benchmark decode throughput, using a DISTINCT prompt per repetition.

Why distinct prompts matter: --spec-type ngram-mod accumulates a draft store
across requests within a server process. Repeating one prompt makes each rep
faster than the last -- on a freshly started server we measured a prose prompt
go 31.8 -> 31.2 -> 35.1 -> 81.2 -> 215.5 tok/s over five identical requests, a
6.8x inflation that is pure cache, not model speed. Setting cache_prompt=false
does NOT prevent it; the state lives in the speculator, not the prompt cache.

So: every repetition here uses different content. Numbers are therefore lower
than a naive repeat-the-same-prompt harness will report, and are the ones you
should trust.

Usage: bench.py <label> <dir-with-src*.txt> [reps]
       QFN_API=http://127.0.0.1:9000 bench.py ...
"""
import json, sys, os, glob, urllib.request, statistics

API = os.environ.get("QFN_API", "http://127.0.0.1:9000")
label = sys.argv[1]
srcdir = sys.argv[2] if len(sys.argv) > 2 else "bench/prompts"
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 5

srcs = sorted(glob.glob(os.path.join(srcdir, "src*.txt")))
if not srcs:
    sys.exit(f"no src*.txt found in {srcdir}")

# Distinct prose topics -- no two reps generate similar text.
TOPICS = [
    "consistent hashing with virtual nodes",
    "how a copy-on-write filesystem snapshot works",
    "the CAP theorem and where real databases actually sit",
    "how TCP congestion control recovers from packet loss",
    "why floating point addition is not associative",
    "how a generational garbage collector decides what to promote",
    "the tradeoffs between B-trees and LSM trees",
]

def decode_rate(prompt, mx=1200):
    body = json.dumps({"messages": [{"role": "user", "content": prompt}],
                       "max_tokens": mx, "temperature": 0.0, "top_p": 0.95, "top_k": 20,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(API + "/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))["timings"]

def report(name, xs):
    m = statistics.mean(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    print(f"{label:16s} {name:10s} {m:7.2f} +/- {sd:5.2f} tok/s   "
          f"min {min(xs):7.2f}  max {max(xs):7.2f}  n={len(xs)}", flush=True)

# copy-heavy: a different source file each rep
xs = []
for i in range(REPS):
    src = open(srcs[i % len(srcs)]).read()
    p = ("Here is a C++ header:\n\n```cpp\n" + src +
         "\n```\n\nReproduce the ENTIRE file verbatim in a single code block, "
         "changing only the copyright year to 2026. Output the full file, no commentary.")
    xs.append(decode_rate(p)["predicted_per_second"])
report("copy-edit", xs)

# prose: a different topic each rep
xs = []
for i in range(REPS):
    xs.append(decode_rate(f"Write a detailed explanation of {TOPICS[i % len(TOPICS)]}.")
              ["predicted_per_second"])
report("prose", xs)
