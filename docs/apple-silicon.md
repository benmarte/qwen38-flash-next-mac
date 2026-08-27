# Running this on Apple Silicon (Metal)

> Port of [0xBakeer/qwen38-flash-next-spark](https://github.com/0xBakeer/qwen38-flash-next-spark)
> to macOS/Metal. All credit for the original recipe and the n-gram-table insight goes there.

The recipe works on an Apple Silicon Mac with 128 GB unified memory, but the documented
`-ot` incantation is **silently a no-op on the Metal backend** — the 51B n-gram table
stays fully wired. This page explains why, gives two fixes, and shows how to reproduce
every number.

Verified on **Apple M5 Max, 128 GB unified memory, macOS (Darwin 25.5.0)**, llama.cpp
PR #27742 @ `035e22731` (build 10656), `unsloth/Qwen3.8-Flash-Next-GGUF` **UD-Q4_K_XL**.
Neither patch in `patches/` applied — `rowband-ple-quant` is only needed if you quantize
yourself, and `canreuse-qwen4exp` targets CUDA graph capture.

## TL;DR

**Re-split the GGUF so `per_layer_token_embd` is the first tensor of a shard, then use no
`-ot` at all.** That is both the fastest and the simplest configuration:

```bash
python3 resplit.py <stock-shard-00001-of-00004.gguf> <outdir>   # ~3 min, one time

llama-server \
  -m <outdir>/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00002.gguf \
  -lm mmap \
  --cache-type-k f16 --cache-type-v f16 \
  --spec-type ngram-mod \
  --mmproj mmproj-F16.gguf --image-min-tokens 1024 \
  --ctx-size 131072 --n-gpu-layers 999 --parallel 1 -fa on --jinja
```

Differences from the Linux/CUDA recipe:

1. **`-ot per_layer_token_embd=CPU` does nothing here.** Either re-split (best) or use a
   three-entry `-ot` (§2, costs throughput).
2. **f16 KV is mandatory**, not merely advisable — q8_0 aborts (§4).
3. **Don't run `tools/warm_table.py`** (§7).
4. `--spec-type ngram-mod` is worth 5.9x on copy-heavy work here, and nothing on
   prose (§5).

## 1. Why `-ot per_layer_token_embd=CPU` alone does nothing on Metal

Control (`-lm mmap`, no `-ot`) and the documented invocation produce **byte-identical**
buffer tables, identical wired memory (89 GB) and identical RSS (80.7 GiB):

```
load_tensors:   CPU_Mapped model buffer size = 27963.27 MiB
load_tensors:  MTL0_Mapped model buffer size = 47271.63 MiB
load_tensors:  MTL0_Mapped model buffer size = 30882.75 MiB
```

llama.cpp **already** assigns `per_layer_token_embd` + `token_embd` to `CPU_Mapped`
without being asked (27465.95 + 497.31 = 27963.27 MiB). The flag changes nothing.

Yet the pages stay resident *and wired*:

```
$ vmmap -w <pid> | grep <model-blob>
mapped file  [ 46.2G  46.2G   0K   0K ] SM=SHM   <shard 2>
              VSIZE  RSDNT DIRTY SWAP
```

`SM=SHM`, 100% resident, zero dirty. Root cause is
`llama_model_loader::get_mapping_range()` (`src/llama-model-loader.cpp:1386`), which
collapses to a single **min/max span**:

```cpp
*first = std::min(*first, weight->offs);
*last  = std::max(*last,  weight->offs + ggml_nbytes(tensor));
```

`src/llama-model.cpp:1718` maps that whole span into one Metal buffer via
`ggml_backend_dev_buffer_from_host_ptr`. So **any tensor assigned to another backend that
physically lies between two Metal-owned tensors is swept into the Metal buffer and
wired.** `unmap_fragment()` (`llama-model-loader.cpp:1699-1701`) only trims the ends of
the range; it cannot punch a hole in the middle.

On CUDA this never surfaces: compute weights are copied into a separate `cudaMalloc`
device allocation, so the table genuinely stays in host page cache. Metal's unified
memory has no such separation — `*_Mapped` buffers *are* the file.

### The layout that triggers it

`per_layer_token_embd` sits near the front of shard 2, with Metal tensors on both sides:

```
    0.000 MiB   644.141 MiB  output.weight          <- Metal
  644.141 MiB     3.320 MiB  output_hc_down.weight  <- Metal
  647.461 MiB     0.039 MiB  output_hc_norm.weight  <- Metal
  647.500 MiB     3.320 MiB  output_hc_up.weight    <- Metal
  650.820 MiB 27465.952 MiB  per_layer_token_embd   <- CPU, sandwiched
28116.772 MiB   644.141 MiB  token_embd.weight      <- CPU
28760.913 MiB    15.938 MiB  blk.0.attn_gate.weight <- Metal resumes
```

`output*` in front + `blk.*` behind ⇒ span = `[0, 47271.63 MiB]` = the entire shard.

Note the table is `iq4_nl` in *every* quant, so it is a flat 26.82 GiB whether you run
IQ1_S or Q4_K_XL.

## 2. Workaround A — three-entry `-ot` (works on a stock GGUF, costs throughput)

Evict everything that physically precedes the table so the span starts past it:

```
-ot "per_layer_token_embd=CPU,output\.weight=CPU,output_hc_=CPU"
```

| | stock recipe | + all three |
|---|---:|---:|
| `MTL0_Mapped` shard 2 | 47271.63 MiB | **18804.36 MiB** |
| system wired | 89 GB | **62 GB** |

(measured on UD-IQ3_XXS — same mechanism, smaller numbers, quicker to A/B)

**All three entries are required.** Dropping `output_hc_` alone leaves 6.68 MiB of tiny
tensors in front of the table and silently re-wires all 26.82 GiB.

The cost is real: this demotes `lm_head` (644 MiB) to the CPU, which then runs a
644 MiB matvec per token. See §5c for measured numbers.

## 3. Workaround B — re-split so the table starts a shard (recommended)

**Nothing is extracted, removed, or externalised.** The table stays fully inside the
GGUF, byte-identical, on disk. Only its *offset* changes: it becomes the **first** tensor
of shard 2 instead of the fifth. Because the span is computed per file, Metal's span for
shard 2 then begins *after* the table, and `lm_head` never leaves the GPU.

Target layout:

```
shard 1:    4 tensors    0.65 GiB   first=output.weight          (all Metal)
shard 2: 1220 tensors  103.04 GiB   first=per_layer_token_embd   (outside Metal span)
```

[`resplit.py`](resplit.py) does this. It reads the stock shards with `GGUFReader`
(`np.memmap`, so no full load), copies every KV pair, re-emits the tensors in the
original order, and forces a shard boundary immediately before the table:

```python
if name == BOUNDARY_TENSOR and len(w.tensors[-1]) > 0:
    w.tensors.append({})       # PLE becomes the first tensor of the new shard
```

Requirements: `numpy`, and llama.cpp's bundled `gguf-py` on `PYTHONPATH` (the script adds
it). Needs ~104 GiB free — it writes a new copy; the stock model is untouched.

```bash
python3 resplit.py .../UD-Q4_K_XL-00001-of-00004.gguf ~/models/qwen38fn-resplit --dry-run
python3 resplit.py .../UD-Q4_K_XL-00001-of-00004.gguf ~/models/qwen38fn-resplit
```

Dry run prints the plan; the real run took ~3 min (≈730 MB/s).

Load it with **no `-ot` flag at all**:

```
load_tensors:   CPU_Mapped model buffer size = 28110.09 MiB   <- PLE + token_embd
load_tensors:  MTL0_Mapped model buffer size =   650.82 MiB   <- lm_head, on GPU
load_tensors:  MTL0_Mapped model buffer size = 77405.57 MiB   <- blk.* only
```

**Ideally the shards would be cut this way at quant time.** It costs nothing and removes
the Metal caveat entirely.

### Two gotchas if you adapt the script

- `add_tensor_info()` expects the **byte** shape when dtype is `uint8`; it converts back
  to the logical shape itself. Passing `t.shape` fails with
  `Quantized tensor bytes per row (2560) is not a multiple of Q8_0 type size (34)`.
  Pass `t.data.shape`.
- The writer is a state machine: `write_header_to_file()` →`write_kv_data_to_file()` →
  **`write_ti_data_to_file()`** → `write_tensor_data()`. Skipping the tensor-info step
  fails with `Expected output file to contain tensor info or weights, got KV_DATA`.

## 4. Quantized KV cache aborts (confirms README issue #2 on Metal)

```
src/models/qwen4exp.cpp:544: GGML_ASSERT(inp->self_k_rot == nullptr && inp->self_v_rot == nullptr) failed
  build_layer_attn -> llama_model_qwen4exp::graph -> llama_context::process_ubatch
```

Fires during load-time warmup with `--cache-type-k q8_0 --cache-type-v q8_0`. Worth
noting it only triggered once `-ot` was in play — q8_0 KV ran fine without tensor
overrides, so this is easy to hit *only after* following the recipe. At 24 KB/token f16
is cheap anyway: 131k context = 4.1 GiB.

## 5. Performance (UD-Q4_K_XL, re-split)

**Methodology, and a trap worth knowing about.** `--spec-type ngram-mod` accumulates a
draft store that persists for the life of the server process. Repeating a prompt therefore
measures the cache rather than the model. On a freshly started server, five *identical*
prose requests gave:

```
31.8   31.2   35.1   81.2   215.5 tok/s      <- 6.8x inflation, pure artifact
```

`cache_prompt: false` does not prevent it — the state is in the speculator. All numbers
below use a **distinct prompt per repetition** (a different source file, a different prose
topic) and a **fresh server per configuration**, 5 reps, `temperature=0`,
`timings.predicted_per_second` so prefill is excluded.

An earlier revision of this document reported figures taken with repeated prompts; two were
overstated roughly 3x. They are corrected below. A useful sanity signal: with clean
methodology the slow tasks have very tight stdevs (±0.4 to ±1.4). Wide or climbing numbers
mean contamination.

### 5a. What `--spec-type ngram-mod` is worth

| task | spec off | `ngram-mod` | |
|---|---:|---:|---|
| copy-heavy edit | 28.26 ± 1.06 | **165.39 ± 50.65** | **5.9×** |
| free-form prose | 26.63 ± 0.38 | 29.85 ± 1.42 | ~1.1×, i.e. nothing |

Prose is unchanged, which is the expected result: its output shares no n-grams with the
prompt, so there is nothing to draft. The upstream repo reports ~1.4× on copy-heavy work on
a Spark; M5 Max verifies the 50–60 token spans much faster, so the amortization pays off
considerably more.

The copy-heavy stdev (±50) is genuine task variance — the five source files differ in how
much of each can be drafted — not measurement noise.

### 5b. Realistic agentic-coding workloads

| task | tok/s | output |
|---|---:|---:|
| whole-file rewrite | 149.43 ± 38.86 | 1200 tok |
| add a new function (emit full file) | 123.05 ± 39.43 | 1200 tok |
| targeted diff/patch | 29.49 ± 1.29 | 76 tok |
| explain code | 26.57 ± 0.70 | 1186 tok |

Two clean regimes: **emitting a file runs at ~120–150 tok/s** (most of the output is
drafted from the copy in the prompt, so even new code is fast), while **anything that does
not reproduce its input runs at ~27–30 tok/s** — the same as prose, because speculation
contributes nothing there.

### 5c. Re-split vs the `-ot` workaround

Not benchmarked head-to-head, deliberately: the `-ot` route is strictly worse on every
axis, so a precise gap would not inform any decision.

The `-ot` workaround demotes `lm_head` (644 MiB at Q4_K_XL) to the CPU, so a 644 MiB
matvec runs on CPU for every token generated. The re-split leaves it on the GPU. That
difference is structural, not a matter of degree.

Use `-ot` only if you will not re-split. Its real alternative is not "the other config" —
a stock Q4_K_XL needs ~109.6 GiB against Metal's 107.5 GiB limit and will not load at all.

### Reproducing

```bash
python3 tools/bench.py         <label> bench/prompts 5
python3 tools/agentic-bench.py         bench/prompts 5
```

Restart the server between configurations.

## 6. Memory budget on a 128 GB Mac (UD-Q4_K_XL, re-split, full config)

| buffer | GiB |
|---|---:|
| shard 1 → Metal (`lm_head` + `output_hc_*`) | 0.64 |
| shard 2 → Metal (`blk.*`) | 75.6 |
| KV cache @131k f16 | 4.1 |
| recurrent state + compute | 0.9 |
| **Metal total** | **81.2** of 107.5 limit |
| n-gram table + `token_embd` → CPU page cache | 27.5 |
| system wired incl. macOS | ~91 of 128 |

Vision functional, server stable. **It is tight**: expect ~11–19 GiB free and the
compressor active. Sustained runs grew macOS swap (17.3 → 22.6 GB used, swapfile
auto-expanded 18 → 23 GB) without destabilising anything, but this is a 103 GiB model on
a 128 GB box — leave headroom.

Without either fix, Q4_K_XL needs ~109.6 GiB against Metal's 107.5 GiB default limit and
**will not load**. So on Metal the offload is what makes Q4_K_XL viable at all, not merely
more comfortable.

Default limit is reported by `llama-server --list-devices`; it can be raised with
`sudo sysctl iogpu.wired_limit_mb=<MiB>`, which was **not** needed with either fix.

## 7. Don't warm the table on macOS

`tools/warm_table.py` is unnecessary here. The Metal path keeps the mapping resident
until memory pressure evicts it, so there are no major faults to amortize; a 26.8 GiB
sequential read just evicts compute weights you actually need. The recipe's cold/warm
asymmetry is Linux page-cache behaviour.

## 8. Vision

`mmproj-F16.gguf` (**F16, not BF16**, on Metal) loads cleanly alongside `--spec-type
ngram-mod` and either fix. ~1 GiB, no measurable text-throughput impact. The loader warns:

```
Qwen-VL models require at minimum 1024 image tokens to function correctly on grounding tasks
if you encounter problems with accuracy, try adding --image-min-tokens 1024
```

## Suggested upstream change (llama.cpp)

`get_mapping_range()` collapsing to one min/max span means backend tensor assignment
cannot keep a large tensor out of a unified-memory backend buffer unless that tensor
happens to sit at a file boundary. Supporting multiple disjoint ranges per
(file, buffer type) — or a mid-range hole — would make `-ot ...=CPU` behave on Metal the
way it already does on CUDA, and would make the re-split unnecessary.
