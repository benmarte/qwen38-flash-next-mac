# PLE-on-NVMe needs extra `-ot` entries on Metal — `-ot per_layer_token_embd=CPU` alone is a no-op

Reproduced the recipe on Apple Silicon. The trick **does** work, but the documented
incantation is insufficient on the Metal backend and silently does nothing. Posting the
root cause, the workaround, and the measured cost.

## Environment

| | |
|---|---|
| Hardware | Apple M5 Max, 128 GB unified memory, 2.5 TiB NVMe |
| OS | macOS (Darwin 25.5.0) |
| Metal wired limit | 110100 MiB (`iogpu.wired_limit_mb=0`, default) |
| llama.cpp | PR #27742 branch @ `035e22731`, build 10656 (the commit this repo pins) |
| Model | `unsloth/Qwen3.8-Flash-Next-GGUF` **UD-IQ3_XXS** (76.3 GiB, 3 shards) |
| Patches | neither applied (`rowband` not needed; `canreuse` is CUDA-graph specific) |

Note the PLE tensor is `iq4_nl` in *every* quant — Unsloth never quantizes it further —
so it is a flat 26.82 GiB whether you run IQ1_S or Q4_K_XL:

```
per_layer_token_embd.weight   iq4_nl   (160, 320001536)   27465.952 MiB
```

## Finding 1 — `-ot per_layer_token_embd=CPU` is a no-op on Metal

Control (`-lm mmap`, no `-ot`) and test (`-lm mmap -ot per_layer_token_embd=CPU`) produce
**byte-identical** buffer tables:

```
load_tensors:   CPU_Mapped model buffer size = 27963.27 MiB
load_tensors:  MTL0_Mapped model buffer size = 47271.63 MiB
load_tensors:  MTL0_Mapped model buffer size = 30882.75 MiB
```

Identical system wired memory (89 GB) and identical RSS (80.7 GiB) either way.

llama.cpp **already** assigns `per_layer_token_embd` + `token_embd` to `CPU_Mapped`
(27465.95 + 497.31 = 27963.27 MiB ✓) without being asked. The flag changes nothing.

## Finding 2 — CPU assignment does not make it evictable on Metal

Despite the 27963.27 MiB `CPU_Mapped` accounting, the pages stay resident **and wired**:

```
vmmap:  mapped file  [ 46.2G  46.2G   0K   0K ] SM=SHM  <shard 2>
                      VSIZE  RSDNT DIRTY SWAP
```

100% resident, `SM=SHM`. Root cause is in the mmap buffer path:

`src/llama-model-loader.cpp:1386` — `get_mapping_range()` computes a single **min/max span**,
not a set of ranges:

```cpp
*first = std::min(*first, weight->offs);
*last  = std::max(*last,  weight->offs + ggml_nbytes(tensor));
```

`src/llama-model.cpp:1718` then maps that whole span into one Metal buffer:

```cpp
ggml_backend_buffer_t buf = ggml_backend_dev_buffer_from_host_ptr(dev, (char *) addr + first, last - first, max_size);
```

So **any tensor assigned to another backend that physically lies between two Metal-owned
tensors is swept into the Metal buffer and wired.** `unmap_fragment()`
(`llama-model-loader.cpp:1699-1701`) only trims the ends of the range; it cannot punch a hole
in the middle.

On CUDA this never surfaces, because compute weights are copied into a separate `cudaMalloc`
device allocation and the PLE genuinely stays in the host page cache. On Metal's unified
memory there is no such separation.

### The shard-2 layout that triggers it

```
offset        0.000 MiB   size    497.314 MiB   output.weight          <- Metal
offset      497.314 MiB   size      3.320 MiB   output_hc_down.weight  <- Metal
offset      500.635 MiB   size      0.039 MiB   output_hc_norm.weight  <- Metal
offset      500.674 MiB   size      3.320 MiB   output_hc_up.weight    <- Metal
offset      503.994 MiB   size  27465.952 MiB   per_layer_token_embd   <- CPU (sandwiched)
offset    27969.946 MiB   size    497.314 MiB   token_embd.weight      <- CPU
offset    28467.261 MiB   size     12.305 MiB   blk.0.attn_gate.weight <- Metal
...
```

`output*` at the front + `blk.*` at the back ⇒ span = `[0, 47271.63 MiB]` = the entire shard.

## Finding 3 — workaround: evict everything before the PLE

Push the four tensors that precede the PLE onto CPU so the span starts *after* it:

```
-ot "per_layer_token_embd=CPU,output\.weight=CPU,output_hc_=CPU"
```

Result — Metal's span now starts at `blk.0.attn_gate` (28467.26 MiB):

| | stock recipe | + workaround |
|---|---:|---:|
| `MTL0_Mapped` shard 2 | 47271.63 MiB | **18804.36 MiB** |
| System wired | 89 GB | **62 GB** |
| Free | 13 GB | **21 GB** |

47271.63 − 28467.26 = 18804.37 ✓. The full 26.82 GiB PLE table is out of the wired mapping
and now lives in evictable page cache — the recipe's intended behaviour.

### Cost

`output.weight` (lm_head, 497 MiB at IQ3 / 644 MiB at Q4) now runs on CPU every token.
Measured on UD-Q4_K_XL (5 reps, distinct prompt per rep, fresh server):

| task | `-ot` workaround | re-split (below) |
|---|---:|---:|
| copy-heavy edit | 121.11 ± 6.09 | **165.39 ± 50.65** |
| free-form prose | 24.43 ± 4.46 | **29.85 ± 1.42** |

⚠ The `-ot` column was taken with an earlier harness that repeated one prompt, which
inflates `ngram-mod` results (see the methodology note in Finding 5). It is therefore an
upper bound; the real gap is at least this large. The stock GGUF has since been deleted
locally so it has not been re-measured.

Materially worse than the ~6% quoted for the Spark, because the eviction is forced to take
`lm_head` with it. **The clean fix is to re-split the GGUF so `per_layer_token_embd` is the
first tensor of a shard** — Metal then maps zero of it, `lm_head` stays on the GPU, and no
`-ot` is needed at all:

```
CPU_Mapped  model buffer size = 28110.09 MiB   <- PLE + token_embd
MTL0_Mapped model buffer size =   650.82 MiB   <- lm_head, on GPU
MTL0_Mapped model buffer size = 77405.57 MiB   <- blk.* only
```

Ideally the shards would simply be cut this way at quant time; it costs nothing and removes
the Metal caveat entirely.

## Finding 4 — quantized KV cache abort reproduces (README issue #2)

Confirmed on Metal, same assert line:

```
src/models/qwen4exp.cpp:544: GGML_ASSERT(inp->self_k_rot == nullptr && inp->self_v_rot == nullptr) failed
  build_layer_attn -> llama_model_qwen4exp::graph -> llama_context::process_ubatch
```

Fires during load-time warmup with `--cache-type-k q8_0 --cache-type-v q8_0`. f16 KV is fine.
Worth noting it only triggered here once `-ot` was in play; q8_0 KV had been running fine
without tensor overrides.

## Finding 5 — `ngram-mod` is a far bigger win on Metal than on GB10

Unrelated to the NVMe trick, but worth adding to the README's table.

**Methodology warning first**, because it is easy to get this wrong: `--spec-type
ngram-mod` accumulates a draft store for the life of the server process. Repeating a prompt
measures that cache, not the model. On a freshly started server, five *identical* prose
requests gave `31.8 -> 31.2 -> 35.1 -> 81.2 -> 215.5` tok/s — a 6.8x inflation.
`cache_prompt: false` does not prevent it. Numbers below use a distinct prompt per
repetition and a fresh server per configuration, 5 reps, UD-Q4_K_XL, M5 Max:

| task | spec off | `ngram-mod` | |
|---|---:|---:|---|
| copy-heavy edit | 28.26 ± 1.06 | **165.39 ± 50.65** | **5.9×** |
| free-form prose | 26.63 ± 0.38 | 29.85 ± 1.42 | unchanged |

The repo reports ~1.4× on a Spark. M5 Max verifies the 50–60 token spans much faster, so
the amortization pays off considerably more. Prose is unchanged, as expected — its output
shares no n-grams with the prompt.

Realistic agentic-coding tasks split into two clean regimes:

| task | tok/s |
|---|---:|
| whole-file rewrite | 149.43 ± 38.86 |
| add a new function (emit full file) | 123.05 ± 39.43 |
| targeted diff/patch | 29.49 ± 1.29 |
| explain code | 26.57 ± 0.70 |

Emitting a file runs at ~120–150 tok/s even when the code is new, because the surrounding
file is drafted from the prompt. Anything that does not reproduce its input runs at the
unaccelerated ~27–30 tok/s.

## Finding 6 — mmproj works alongside `ngram-mod`

`mmproj-F16.gguf` loads clean with speculation enabled, costs ~1 GiB, and does not affect text
throughput. Vision inference verified end-to-end. The loader warns:

```
Qwen-VL models require at minimum 1024 image tokens to function correctly on grounding tasks
if you encounter problems with accuracy, try adding --image-min-tokens 1024
```

## Suggested upstream change (llama.cpp)

`get_mapping_range()` collapsing to a single min/max span means backend tensor assignment
cannot actually keep a large tensor out of a unified-memory backend buffer unless that tensor
happens to sit at a file boundary. Supporting either multiple disjoint ranges per
(file, buffer type), or a mid-range hole, would make `-ot ...=CPU` behave on Metal the way it
already does on CUDA.
