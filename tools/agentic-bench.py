import json,sys,os,urllib.request,statistics
API=os.environ.get("QFN_API","http://127.0.0.1:9000"); src=open(sys.argv[1] if len(sys.argv)>1 else "bench/prompts/header.txt").read(); REPS=5
F=f"```cpp\n{src}\n```\n\n"
TASKS={
 "whole-file-rewrite": F+"Rewrite the ENTIRE file with the copyright year changed to 2026. Output the complete file in one code block.",
 "targeted-patch":     F+"There may be missing include guards. Reply ONLY with a unified diff of the minimal change. No prose.",
 "add-function":       F+"Add a new helper function `static bool is_valid_utf8(const char* s);` with a full implementation. Output the COMPLETE updated file.",
 "explain-code":       F+"Explain in detail what this header does, its main abstractions, and how you would test it.",
}
for name,p in TASKS.items():
    tps=[];ntok=[]
    for _ in range(REPS):
        b=json.dumps({"messages":[{"role":"user","content":p}],"max_tokens":1200,
          "temperature":0.0,"chat_template_kwargs":{"enable_thinking":False}}).encode()
        t=json.load(urllib.request.urlopen(urllib.request.Request(
            API+"/v1/chat/completions",b,{"Content-Type":"application/json"}),timeout=1800))["timings"]
        tps.append(t["predicted_per_second"]); ntok.append(t["predicted_n"])
    m=statistics.mean(tps); sd=statistics.stdev(tps)
    print(f"  {name:20s} {m:7.2f} +/- {sd:5.2f} tok/s   avg_out={statistics.mean(ntok):6.0f} tok",flush=True)
