#!/usr/bin/env python3
"""
Re-split Qwen3.8-Flash-Next GGUF so per_layer_token_embd starts a shard.

Why: llama.cpp maps one contiguous [min,max) span per (file, backend). On Metal
that span becomes a wired shared-memory buffer. Because the PLE table sits
*between* Metal-owned tensors in shard 2, it gets wired even when assigned to
CPU. Putting it at the START of its own shard means the Metal span for that
shard begins after it, so it is never mapped into a Metal buffer -- and unlike
the -ot workaround, output.weight (lm_head) can stay on the GPU.

Target layout:
  shard 1: output.weight, output_hc_*        (all Metal, ~651 MiB)
  shard 2: per_layer_token_embd, token_embd, blk.*   (PLE first => outside Metal span)

Usage:  resplit.py <first-input-shard> <output-dir> [--dry-run]
"""
import sys, os, glob, re
from pathlib import Path

# gguf-py ships inside llama.cpp and is usually not pip-installed. Point
# GGUF_PY at your checkout's gguf-py directory, or pip install gguf.
for _c in filter(None, [os.environ.get("GGUF_PY")] + [
        os.path.expanduser(d) for d in (
            "~/llama.cpp/gguf-py",
            "~/src/llama.cpp/gguf-py",
            "~/Documents/github/ai/llama.cpp/gguf-py",
        )]):
    if os.path.isdir(_c):
        sys.path.insert(0, _c)
        break

try:
    import numpy as np
    from gguf import GGUFReader, GGUFWriter, GGUFValueType
    from gguf.constants import Keys
except ImportError as e:
    sys.exit(f"{e}\n\nNeed numpy and gguf-py. Either `pip install numpy gguf`, or set\n"
             f"GGUF_PY=/path/to/llama.cpp/gguf-py")

BOUNDARY_TENSOR = "per_layer_token_embd.weight"
SKIP_KEYS = {
    Keys.Split.LLM_KV_SPLIT_NO,
    Keys.Split.LLM_KV_SPLIT_COUNT,
    Keys.Split.LLM_KV_SPLIT_TENSORS_COUNT,
    Keys.General.ARCHITECTURE,
    # GGUFReader synthesises these three from the binary header -- they are not
    # real KV pairs. Copying them writes bogus entries that collide with the
    # reader's own on re-read ("Duplicate GGUF.version"). llama.cpp ignores
    # unknown keys so it still loads, but the file is malformed.
    "GGUF.version",
    "GGUF.tensor_count",
    "GGUF.kv_count",
}

def main():
    src = Path(sys.argv[1])
    outdir = Path(sys.argv[2])
    dry = "--dry-run" in sys.argv

    shards = sorted(glob.glob(re.sub(r"-\d{5}-of-\d{5}\.gguf$", "-*-of-*.gguf", str(src))))
    print(f"input shards: {len(shards)}")
    readers = [GGUFReader(s, "r") for s in shards]

    # KV metadata comes from shard 1; arch drives the writer's own key.
    meta = readers[0]
    arch = meta.fields[Keys.General.ARCHITECTURE].contents()
    print(f"arch: {arch}")

    outdir.mkdir(parents=True, exist_ok=True)
    base = re.sub(r"-\d{5}-of-\d{5}\.gguf$", "", src.name)
    w = GGUFWriter(outdir / f"{base}.gguf", arch, use_temp_file=False, dry_run=dry)

    # ---- copy every KV except split.* (regenerated) and architecture (implicit)
    ncopied = 0
    for key, field in meta.fields.items():
        if key in SKIP_KEYS or not field.types:
            continue
        vtype = field.types[0]
        if vtype == GGUFValueType.ARRAY:
            sub = field.types[1]
            w.add_key_value(key, field.contents(), GGUFValueType.ARRAY, sub_type=sub)
        else:
            w.add_key_value(key, field.contents(), vtype)
        ncopied += 1
    print(f"copied {ncopied} KV pairs")

    # ---- collect tensors in original order across shards
    tensors = []
    for r in readers:
        for t in r.tensors:
            tensors.append(t)
    print(f"tensors: {len(tensors)}")

    # ---- register infos, forcing a shard boundary immediately before the PLE
    split_at = None
    for i, t in enumerate(tensors):
        name = str(t.name)
        if name == BOUNDARY_TENSOR and len(w.tensors[-1]) > 0:
            w.tensors.append({})          # force new shard; PLE becomes its first tensor
            split_at = i
        # add_tensor_info expects the *byte* shape when dtype is uint8 (quantized);
        # it converts back to logical shape itself via quant_shape_from_byte_shape.
        w.add_tensor_info(
            name,
            t.data.shape,
            t.data.dtype,
            int(t.n_bytes),
            raw_dtype=t.tensor_type,
        )
    if split_at is None:
        print(f"ERROR: boundary tensor {BOUNDARY_TENSOR} not found", file=sys.stderr)
        return 1

    print(f"\nplan: {len(w.tensors)} shards, boundary before tensor #{split_at}")
    for i, sh in enumerate(w.tensors):
        nb = sum(ti.nbytes for ti in sh.values())
        first = next(iter(sh)) if sh else "(empty)"
        print(f"  shard {i+1}: {len(sh):4d} tensors  {nb/2**30:8.2f} GiB  first={first}")
    if dry:
        print("\n(dry run, nothing written)")
        return 0

    # ---- write
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for i, t in enumerate(tensors):
        w.write_tensor_data(t.data)
        if i % 100 == 0:
            print(f"  {i}/{len(tensors)}", flush=True)
    w.close()
    print("\ndone")
    return 0

if __name__ == "__main__":
    sys.exit(main())
