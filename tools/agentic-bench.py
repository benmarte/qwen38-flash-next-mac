#!/usr/bin/env python3
"""
Benchmark agentic-coding-shaped tasks, using a DISTINCT source file per rep.

See bench.py for why this matters: ngram-mod accumulates a draft store across
requests, so repeating one prompt inflates later reps (measured 6.8x over five
identical prose requests on a fresh server). Every rep here uses different
content.

Restart the server between benchmark runs -- the speculator's state persists for
the life of the process, not the request.

Usage: agentic-bench.py [dir-with-src*.txt] [reps]
"""
import json, sys, os, glob, urllib.request, statistics

API = os.environ.get("QFN_API", "http://127.0.0.1:9000")
srcdir = sys.argv[1] if len(sys.argv) > 1 else "bench/prompts"
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 5

srcs = sorted(glob.glob(os.path.join(srcdir, "src*.txt")))
if not srcs:
    sys.exit(f"no src*.txt found in {srcdir}")

TASKS = {
    "whole-file-rewrite": "Rewrite the ENTIRE file with the copyright year changed to 2026. "
                          "Output the complete file in one code block.",
    "targeted-patch":     "There may be missing include guards. Reply ONLY with a unified diff "
                          "of the minimal change. No prose.",
    "add-function":       "Add a new helper function `static bool is_valid_utf8(const char* s);` "
                          "with a full implementation. Output the COMPLETE updated file.",
    "explain-code":       "Explain in detail what this header does, its main abstractions, and "
                          "how you would test it.",
}

for name, instruction in TASKS.items():
    tps, ntok = [], []
    for i in range(REPS):
        src = open(srcs[i % len(srcs)]).read()
        p = f"```cpp\n{src}\n```\n\n{instruction}"
        body = json.dumps({"messages": [{"role": "user", "content": p}], "max_tokens": 1200,
                           "temperature": 0.0,
                           "chat_template_kwargs": {"enable_thinking": False}}).encode()
        t = json.load(urllib.request.urlopen(urllib.request.Request(
            API + "/v1/chat/completions", body, {"Content-Type": "application/json"}),
            timeout=1800))["timings"]
        tps.append(t["predicted_per_second"]); ntok.append(t["predicted_n"])
    m = statistics.mean(tps); sd = statistics.stdev(tps) if len(tps) > 1 else 0.0
    print(f"  {name:20s} {m:7.2f} +/- {sd:5.2f} tok/s   "
          f"avg_out={statistics.mean(ntok):6.0f} tok", flush=True)
