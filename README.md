# Qwen3.8-Flash-Next on Apple Silicon

Running **Qwen3.8-Flash-Next** (180B, Q4) on a 128 GB Apple Silicon Mac, with vision, a
262k-capable context, and **~156–165 tok/s on agentic coding work**.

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

Measured on Apple M5 Max, 128 GB, UD-Q4_K_XL re-split, 5 reps each.

| agentic task | tok/s |
|---|---:|
| whole-file rewrite | 164.7 ± 9.7 |
| add a new function (emit full file) | 156.0 ± 3.2 |
| explain code | 95.6 ± 61.6 |
| targeted diff/patch | 77.7 ± 37.0 |
| free-form prose | 32.2 ± 6.0 |

Anything that emits a file runs at ~156–165 tok/s, **including writing new code** — the
surrounding file is drafted from context. You only fall to ~32 when the output shares
nothing with the input.

What each piece contributes:

| | copy-heavy | prose |
|---|---:|---:|
| no speculation | 28.9 ± 3.6 | 27.2 ± 0.6 |
| `--spec-type ngram-mod` | **199.1 ± 8.8** | 32.2 ± 6.0 |
| stock GGUF + `-ot` workaround | 121.1 ± 6.1 | 24.4 ± 4.5 |
| **re-split + ngram-mod** (this repo) | **199.1 ± 8.8** | **32.2 ± 6.0** |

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

> If you use a script that symlinks `llama-server` into your `PATH` from a master
> checkout, it will overwrite the qwen4exp binary. `qwen-start` pins the binary by
> absolute path to avoid this.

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

```bash
./qwen-start --show    # check what it resolved
./qwen-start
```

It auto-discovers the binary, model, and mmproj in common locations. Override anything:

| variable | default |
|---|---|
| `QFN_BIN` | auto-discovered qwen4exp `llama-server` |
| `QFN_MODEL` | auto-discovered first shard |
| `QFN_MMPROJ` | auto-discovered `mmproj-F16.gguf` |
| `QFN_PORT` / `QFN_HOST` | `9000` / `127.0.0.1` |
| `QFN_CTX` | `131072` |
| `QFN_SPEC` | `ngram-mod` (`none` to disable) |
| `QFN_OT` | empty — set only for a **stock** (non-re-split) GGUF |
| `QFN_CHAT_TEMPLATE` | unset |

Copy `qwen-start` somewhere on your `PATH` if you want it available everywhere.

### Using a stock GGUF instead (worse, but no re-split)

If you would rather not re-split, all three overrides are required — dropping any one
silently re-wires the whole 26.8 GiB:

```bash
QFN_OT='per_layer_token_embd=CPU,output\.weight=CPU,output_hc_=CPU' ./qwen-start
```

Costs ~34% on prose because it demotes `lm_head` to the CPU.

## Benchmarking

```bash
./qwen-start &
python3 tools/bench.py         mylabel bench/prompts/header.txt 5
python3 tools/agentic-bench.py         bench/prompts/header.txt
```

Decode rate comes from the server's own `timings.predicted_per_second`, so prefill is
excluded. **Use at least 5 repetitions** — single-shot numbers here are unreliable;
individual prose runs ranged 23.5–39.9 tok/s on identical settings.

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
