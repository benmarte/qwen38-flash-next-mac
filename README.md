# Qwen3.8-Flash-Next on Apple Silicon

Running **Qwen3.8-Flash-Next** (180B, Q4) on a 128 GB Apple Silicon Mac, with vision, a
262k-capable context, at **~120–150 tok/s when emitting files** (and ~27–30 tok/s
for reasoning-only output).

This is the macOS/Metal counterpart to
[0xBakeer/qwen38-flash-next-spark](https://github.com/0xBakeer/qwen38-flash-next-spark),
which does the same thing on an NVIDIA DGX Spark. That recipe's central trick — keeping
the model's 51.2B-parameter n-gram embedding table out of accelerator memory — **does not
work as documented on Metal**. This repo explains why, and fixes it.

## The short version

Qwen3.8-Flash-Next's 180B parameters split into ~128.8B of compute weights and a **51.2B
n-gram/PLE embedding table** that is only ever *gathered* from, never multiplied. That
table can live in ordinary page cache instead of accelerator memory. At Q4 it is a flat
**26.82 GiB** — it is `iq4_nl` in every quant, so the figure does not change between
IQ1_S and Q4_K_XL.

The upstream recipe achieves this with `-ot per_layer_token_embd=CPU`. On Metal that flag
is **silently a no-op**: llama.cpp already assigns the tensor to the CPU buffer, and it
gets wired into Metal's mapping anyway. The cause is that llama.cpp maps one contiguous
`[min,max)` span per (file, backend), and the table sits *between* Metal-owned tensors.

**The fix is to re-split the GGUF so the table is the first tensor of a shard.** Metal's
span then starts after it. Nothing is extracted or removed — the same bytes stay in the
same file, at a different offset.

Full derivation with source citations: **[docs/apple-silicon.md](docs/apple-silicon.md)**.

## Results

Apple M5 Max, 128 GB, UD-Q4_K_XL re-split. **5 reps, distinct prompt per rep, fresh server
per configuration** — see [Benchmarking](#benchmarking) for why that matters.

| agentic task | tok/s |
|---|---:|
| whole-file rewrite | 149.4 ± 38.9 |
| add a new function (emit full file) | 123.1 ± 39.4 |
| targeted diff/patch | 29.5 ± 1.3 |
| explain code | 26.6 ± 0.7 |

There are two regimes, and the gap between them is large:

- **Emitting a file: ~120–150 tok/s.** Most of the output is drafted from the copy in
  your prompt, so even writing new code is fast.
- **Everything else: ~27–30 tok/s.** Explaining, reasoning, or emitting a small diff shares
  nothing with the input, so speculation cannot help.

Since agentic coding is mostly the first kind, that is where you will spend your time — but
a reasoning-heavy turn drops to the floor rate.

What speculation is worth:

| | copy-heavy | prose |
|---|---:|---:|
| no speculation | 28.3 ± 1.1 | 26.6 ± 0.4 |
| **`--spec-type ngram-mod`** | **165.4 ± 50.7** | 29.9 ± 1.4 |

**5.9x on copy-heavy work, and nothing on prose** — as expected, since prose output shares
no n-grams with the prompt. `ngram-mod` needs no draft model and no extra memory, and is
exact: the target verifies every token, so output is identical.

Memory: **81.2 GiB Metal** of a 107.5 GiB default limit, with the 26.8 GiB table in
evictable page cache. Without the fix the model needs ~109.6 GiB and **will not load**.

## Requirements

- **Apple Silicon Mac with 128 GB unified memory.** 96 GB is not enough for Q4_K_XL;
  try `UD-IQ4_XS` (87.2 GiB) or `UD-Q3_K_XL` (83.8 GiB) instead.
- **~210 GiB free disk** during setup (104 GiB download + 104 GiB re-split output). You
  can delete the original afterwards, leaving ~104 GiB.
- **Python 3 with `numpy`** for the re-split step.
- A llama.cpp build with the **`qwen4exp`** architecture — currently
  [PR #27742](https://github.com/ggml-org/llama.cpp/pull/27742), not in master.

## Setup

### 1. Build llama.cpp with qwen4exp support

`qwen4exp` is not in master. A stock `llama-server` fails with
`unknown model architecture: 'qwen4exp'`. Build the PR branch in a **separate directory**
so it does not fight your normal llama.cpp:

```bash
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp-qwen4exp
cd llama.cpp-qwen4exp
git fetch origin pull/27742/head:qwen4exp
git checkout qwen4exp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server
```

Neither patch from the upstream repo is needed here: `rowband-ple-quant` only matters if
you quantize yourself, and `canreuse-qwen4exp` targets CUDA graph capture.

> **Watch out:** if you use a helper that symlinks `llama-server` into your `PATH` from a
> master checkout, it will silently replace this binary and the model stops loading.
> Invoke the qwen4exp build by absolute path, or keep it out of `PATH` entirely.

### 2. Download the model and vision projector

```bash
hf download unsloth/Qwen3.8-Flash-Next-GGUF --include "UD-Q4_K_XL/*"
hf download unsloth/Qwen3.8-Flash-Next-GGUF --include "mmproj-F16.gguf"
```

Use **`mmproj-F16.gguf`**, not `BF16` — Metal handles F16 natively.

### 3. Re-split so the PLE table starts a shard

This is the step that makes it work.

```bash
python3 tools/resplit.py <path>/UD-Q4_K_XL/...-00001-of-00004.gguf ~/models/qwen38fn-resplit --dry-run
python3 tools/resplit.py <path>/UD-Q4_K_XL/...-00001-of-00004.gguf ~/models/qwen38fn-resplit
```

The dry run prints the plan; expect:

```
shard 1:    4 tensors    0.65 GiB   first=output.weight
shard 2: 1220 tensors  103.04 GiB   first=per_layer_token_embd.weight
```

Takes ~3 minutes. The original model is not modified — delete it afterwards if you want
the space back.

### 4. Run

There is no launcher in this repo on purpose — run it however suits you. The recipe is
this command:

```bash
llama.cpp-qwen4exp/build/bin/llama-server \
  -m ~/models/qwen38fn-resplit/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00002.gguf \
  --alias qwen3.8-flash-next \
  --host 127.0.0.1 --port 9000 \
  -c 131072 \
  -ngl 999 \
  --jinja -fa on \
  --parallel 1 \
  -lm mmap \
  --cache-type-k f16 --cache-type-v f16 \
  --spec-type ngram-mod \
  --mmproj ~/models/mmproj-F16.gguf --image-min-tokens 1024 \
  --temp 1.0 --top-p 0.95 --top-k 20
```

**Every flag below is load-bearing.** Four of them fail in ways that are easy to miss:

| flag | why | if you omit it |
|---|---|---|
| the **qwen4exp binary path** | `qwen4exp` is not in master | `unknown model architecture: 'qwen4exp'` — and note that scripts which symlink `llama-server` into your `PATH` from a master checkout will silently replace this binary |
| `-lm mmap` | the offload depends on the file being mapped | `--mlock` / `--no-mmap` wires the whole model and defeats the fix **with no error** |
| `--cache-type-k/v f16` | quantized KV is broken on this arch | `q8_0` aborts at `qwen4exp.cpp:544` during load-time warmup |
| `--parallel 1` | concurrency is broken on this arch | a second in-flight request crashes the server |
| `--spec-type ngram-mod` | 5.9x on copy-heavy work | **no error** — you just get a server ~6x slower whenever the model emits a file |
| `--mmproj` + `--image-min-tokens 1024` | vision | **no error** — vision is simply absent |

The last two are the dangerous ones: omit them and everything works, just far worse, with
nothing to tell you.

### Verifying the offload actually worked

The buffer-size lines are **only printed at `-lv 4`** — at the default verbosity you will
see nothing, so add it for one run:

```bash
llama-server ... -lv 4 2>&1 | grep -E "CPU_Mapped|MTL0_Mapped"
```

A correct re-split load looks like this:

```
CPU_Mapped  model buffer size = 28110.09 MiB   <- PLE + token_embd
MTL0_Mapped model buffer size =   650.82 MiB   <- lm_head, on GPU
MTL0_Mapped model buffer size = 77405.57 MiB   <- blk.* only
```

If instead you see `MTL0_Mapped` buffers summing to roughly your whole model size, the
offload is **not** working and the table is wired.

Cross-check against the OS — the mapped file should be only partly resident, which is
impossible for wired pages:

```bash
vmmap -w $(pgrep -f llama-server) | grep <your-model>.gguf
# mapped file [103.0G  85.7G   0K   0K] SM=SHM   <- VSIZE > RSDNT means pages are evictable
```

Note that overall "wired" memory stays high regardless: the ~76 GiB of compute weights
*must* be GPU-resident. The offload only removes the 26.8 GiB table, so judge success by
the buffer split and by resident-vs-VSIZE, not by the wired total.

### Client configuration

`llama-server` **ignores the `model` field in requests** — it answers any model id,
including nonsense ones, with whatever is loaded. A client pointed at the wrong id gets
plausible answers from the wrong model instead of an error. If you run several models on
one port, check `curl localhost:9000/v1/models` before trusting which one replied.

For vision, your client also needs to be told the model accepts images. Clients commonly
gate this on their own metadata and will strip images before sending if it says text-only.

## Benchmarking

```bash
# start the server (see step 4), then:
python3 tools/bench.py         mylabel bench/prompts 5
python3 tools/agentic-bench.py         bench/prompts 5
```

Both honour `QFN_API` (default `http://127.0.0.1:9000`). Decode rate comes from the
server's own `timings.predicted_per_second`, so prefill is excluded.

### ⚠ ngram-mod accumulates state across requests — do not repeat prompts

`--spec-type ngram-mod` builds a draft store that persists for the life of the server
process. **Sending the same prompt repeatedly measures that cache, not the model.** On a
freshly started server, five identical prose requests gave:

```
31.8   31.2   35.1   81.2   215.5 tok/s      <- 6.8x inflation, pure artifact
```

Setting `cache_prompt: false` does **not** prevent it — the state lives in the speculator,
not the prompt cache.

This is easy to get wrong and it inflates results dramatically. Two tasks in an earlier
draft of this README were overstated ~3x by exactly this mistake (`targeted-patch` 77.7 vs
a true 29.5; `explain-code` 95.6 vs a true 26.6).

The harnesses here therefore use a **different source file and a different prose topic for
every repetition**. Also **restart the server between configurations** — the store does not
reset between requests.

A good sanity signal: with clean methodology the low-throughput tasks have tiny standard
deviations (±0.4 to ±1.4). If you see prose at ±6 or higher, or climbing run-over-run, you
are measuring the cache.

## Gotchas

- **Quantized KV cache aborts.** `--cache-type-k q8_0` dies at `qwen4exp.cpp:544` during
  load-time warmup. Keep f16; at 24 KB/token, 131k context is only 4.1 GiB.
- **Concurrency aborts.** Use `--parallel 1`; a second in-flight request crashes.
- **Don't run the upstream `warm_table.py`.** It is Linux page-cache behaviour; on macOS
  it just evicts compute weights you need.
- **`llama-server` ignores the `model` field.** It answers *any* model id with whatever is
  loaded, including nonsense ids — so a misconfigured client never errors, it just gets
  answers from the wrong model. If you point multiple client profiles at one port, verify
  with `curl localhost:9000/v1/models`.
- **It is tight.** Expect ~11–19 GiB free with the compressor active. Sustained runs grew
  macOS swap without destabilising anything, but leave headroom.

## Credits

- **[0xBakeer/qwen38-flash-next-spark](https://github.com/0xBakeer/qwen38-flash-next-spark)**
  — the original recipe, the DGX Spark measurements, and the insight that the n-gram table
  can be served from outside accelerator memory. This repo is a port of that idea, and
  exists only because that work was documented carefully enough to reproduce.
- **[Qwen](https://github.com/QwenLM)** for the model and the tech report describing the
  n-gram/PLE design.
- **[Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)** for the GGUF quants
  and llama.cpp PR #27742.
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** for everything else.

## Contributing upstream

[docs/upstream-issue.md](docs/upstream-issue.md) is written as an issue report for the
Spark repo. [docs/apple-silicon.md](docs/apple-silicon.md) is structured to drop in as
their `docs/apple-silicon.md`.

The underlying llama.cpp limitation is worth fixing properly: `get_mapping_range()`
collapsing to one min/max span means backend tensor assignment cannot keep a large tensor
out of a unified-memory backend buffer unless it happens to sit at a file boundary.
Supporting disjoint ranges per (file, buffer type) would make `-ot ...=CPU` behave on Metal
the way it already does on CUDA, and make the re-split unnecessary.

## License

MIT — same as the upstream recipe.
