# HT5 quantization for Qwen4-35B-A3B

**HT5 is HGN store `16`, variant `0x130a`: a circular five-bit trellis with a 16-bit state and the `pk16` codebook.** A code is a transition, not an index into a 32-entry scalar table. The payload encodes a blockwise Hadamard-rotated matrix. Separate binary16 vectors carry the input and output gains. The wire format, this repository's encoding recipe, and the full model's mixed-precision profile are separate contracts.

## 1. HGN wire format

HT5 uses the little-endian HGN v2 container. The header is 104 bytes, and the tensor table contains one 160-byte record per tensor. All offsets below are byte offsets from the start of the header or record. Offsets stored in the file are absolute, not relative to the data section.

| Header offset | Field |
| ---: | --- |
| 0 | Four bytes `HGN1` (`0x314e4748` as a LE `u32`) |
| 4 | Version, `u32` = 2 |
| 8 | Tensor count, `u64` |
| 16 | Tensor table offset, `u64` = 104 |
| 24 | Data section offset, `u64`, aligned to 64 |
| 32 | File size in bytes, `u64` |
| 40 | 64-byte NUL-terminated ASCII model identity |

| Record offset | Field |
| ---: | --- |
| 0 | 96-byte NUL-terminated ASCII tensor name |
| 96 | Store ID, `u32` |
| 100 | Rank, `u32` |
| 104 | Four `i64` dimensions in logical order, unused slots zero |
| 136 | Payload offset, `u64`, aligned to 64 |
| 144 | Payload size in bytes, `u64`, excluding alignment padding |
| 152 | XOR of all little-endian `u32` payload words; zero-extend any partial final word |
| 156 | Store variant, `u32` |

The writer zero-fills alignment gaps and ends the file at the last payload byte rather than rounding up the final file length. The verification reader enforces the canonical generated layout; the HGN importer also accepts non-overlapping append-only layouts. The main file of this profile has data offset `260480`.

The low byte of an HT variant is twice the symbol width. Bits 8–11 select the codebook (`3` = `pk16`, `2` = `mul1`); bit 12 is the RDNA form flag. HT4 `pk16` is `16/0x1308`, HT4 `mul1` is `16/0x1208`, and HT5 is `16/0x130a`. An HT4 reader does not become an HT5 reader just by accepting the new variant: the tile footprint, shift, history width, and wrap change. No codebook, per-tile scales, or padding are embedded in the HT5 payload.

### Tile order and addressing

Each `16 × 16` tile contains 256 symbols, 1,280 bits, or **160 bytes**. For a dense `N × K` matrix that is `N*K*5/8` bytes. For rank three, multiply by the expert count. The kernel operates on complete `128 × 128` Hadamard blocks; `N` and `K` are multiples of 128. Here `r,c` are the zero-based coordinates **in the rotated matrix**, `e` is the zero-based expert index, `//` is floor division, and `%` is nonnegative remainder.

| Tensor | Logical shape | Tile index `t` |
| --- | --- | --- |
| Dense | `[N,K]` | `((r//128)*(K//16) + c//16)*8 + (r%128)//16` |
| Routed down | `[256,2048,512]` | `e*(N*K//256) + dense_t`, with `N=2048`, `K=512` |
| Fused routed gate/up | `[256,1024,2048]` | `((e*4 + b)*(K//16) + c//16)*16 + p*8 + (r%128)//16`, where `K=2048`, `p=r//512`, `b=(r%512)//128` |

The tile starts at `payload_offset + 160*t`. Dense layout visits 128-row bands, then 16-column strips, then the eight 16-row tiles within the strip. Routed down repeats this for each expert. In fused gate/up, rows `0..511` are gate and `512..1023` are up. For each expert and local 128-row band, pair the gate band with the matching up band. Within each 16-column strip write all eight gate tiles, then all eight up tiles. Do not serialize the entire gate matrix followed by the entire up matrix or treat the fused record as one tall dense matrix. A gate/up band pair occupies `327680` bytes.

Within a tile, the symbol at stream index `i` represents local coordinate `row=(i//8)%16`, `col=8*(i//128)+i%8`. This visits the left eight columns of all 16 rows, then the right eight columns of all 16 rows. Pack the 256 five-bit values in stream order, most-significant bit first *within* each value. Fill each 32-bit word from bit 31 down to bit 0 and serialize the 40 words **little-endian**. Symbols can straddle a word. This is not a stream of MSB-first bytes.

### Circular state and `pk16`

The state at position `i` is the 16-bit window whose last five bits are symbol `d[i]`. Its first 11 bits are the history entering this position. The window wraps at the **tile** boundary, never between tiles.

```text
history = ((d[253] & 1) << 10) | (d[254] << 5) | d[255]
for i = 0..255:
    state = (history << 5) | d[i]
    M[tile_coordinate(i)] = pk16(state)
    history = state & 0x7ff
```

For a decoder that does not unpack 256 symbols, define stream `bit(j)` as `(word[j//32] >> (31 - j%32)) & 1`. Take the following 16 bits, in order, to form `state` at `i`: `bit((5*i - 11 + k) % 1280)` for `k=0..15`. Use nonnegative modulus even for `i=0,1,2`.

For any `state` in `0..65535`, calculate two independent wrapping `u16` products, sum the four resulting unsigned bytes, and round once to IEEE binary16, nearest with ties to even:

```text
p = (state * 0x8d27) & 0xffff
q = (state * 0xb27b) & 0xffff
a = (p & 255) + (p >> 8) + (q & 255) + (q >> 8)
pk16(state) = F16_RNE((1774*a - 905216) / 262144)
```

The division is exact as a rational before rounding. Do not replace the two wrapped products with an HT4 `mul1` formula, or round the two products' contributions separately. Widen the binary16 results to F32 if needed by the kernel. See [the codebook implementation](src/ht_codebook.rs).

| State | Binary16 bits |
| ---: | ---: |
| `0x0000` | `0xc2e8` |
| `0x0001` | `0xb257` |
| `0x1234` | `0x403c` |
| `0x8000` | `0xbee2` |
| `0xffff` | `0x32a8` |

SHA-256 of the 65,536 binary16 entries in state order, serialized LE: `7d19dd682845fb70f988c1c334fb393369fb906bf0c813812e8e6126d029cbfb`.

### Rotation vectors and dequantization

An HT5 tensor's logical unrotated weights are `W`. Every `128 × 128` block of the decoded rotated matrix `M` reconstructs a block of weights as

```text
H[i,j] = (-1)^popcount(i & j) / sqrt(128)
W_hat  = diag(sv) H M H diag(su)
```

Use the 128 gains belonging to the block on each axis. The Hadamard is normalized and symmetric; two unnormalized Sylvester transforms followed by a single division by 128 give the same mathematical transform. `W_hat` is in normal row/column order, not tile order.

| Weight suffix | Input gains `su` | Output gains `sv` |
| --- | --- | --- |
| Dense `<base>.weight` | `<base>.suh`, `[K]` | `<base>.svh`, `[N]` |
| `.mlp.experts.gate_up_proj.weight` | `.mlp.experts.su`, `[2048]`, shared | `.mlp.experts.gate_up_proj.svh`, `[256,1024]` |
| `.mlp.experts.down_proj.weight` | `.mlp.experts.down_proj.suh`, `[256,512]` | `.mlp.experts.down_proj.svh`, `[256,2048]` |

These are ordinary `2/0` little-endian binary16 tensors indexed by logical row/column and, where present, expert. **Decode them as gains, not sign bits.** In the published HT5 file, the 5,818,368 input gains have absolute values from `0.99267578125` to `1.0078125`; only `lm_head.suh` is entirely exact `±1`. An implementation using only their signs will silently produce different weights. This branch's encoder generates exact `±1` input gains; this is an encoder choice, not a format rule.

## 2. Encoding recipe in this branch

This is a deterministic, weight-only quantizer. It does not need calibration prompts or activations, estimate a Hessian, learn a rotation or codebook, or reproduce the publisher's quantization recipe.

### Build the rotated targets

1. Generate signs independently for each rotation tensor, keyed by its full HGN tensor name. Hash the UTF-8 key with FNV-1a 64 (offset `0xcbf29ce484222325`, prime `0x100000001b3`), XOR the user seed, then advance SplitMix64 once per element. Use `+1` if the result's top bit is zero, `-1` otherwise. Flatten rank-2 vectors expert-major and generate once; do not restart the PRNG at each expert or band.
2. Store `su` as those input signs. For each logical row, accumulate `sum(w*w)` in column order in F64 and compute `sqrt(sum/K)` in F64. Convert directly to F16 with ties to even and apply the generated `sv` sign. An all-zero row gets positive zero; a nonzero RMS that rounds to zero uses the signed smallest F16 subnormal. Reject a scale that rounds to infinity.
3. Divide weights by the **stored** row gain and multiply by the input sign (equivalently divide by the input gain in this encoder). A zero-gain row contributes zero. For each complete 128-by-128 block, run unnormalized H128 butterflies along rows first, then columns, in F64. In each axis, visit butterfly half-spans `1,2,4,8,16,32,64`; replace each pair `(a,b)` by `(a+b,a-b)`. Divide by 128 once after the second axis, then narrow to F32. The target is `H diag(sv)^-1 W diag(su)^-1 H`, with the zero-row convention above. Read each resulting tile in the stream order from §1. The encoder rejects nonfinite targets or magnitudes above `1e17` to keep accumulated F32 path costs finite.

The [SplitMix64 implementation](src/codec.rs) uses wrapping `u64` arithmetic and logical right shifts. Its per-element step is:

```text
state += 0x9e3779b97f4a7c15
z = (state ^ (state >> 30)) * 0xbf58476d1ce4e5b9
z = (z ^ (z >> 27)) * 0x94d049bb133111eb
sign = +1 if ((z ^ (z >> 31)) >> 63) == 0 else -1
```

### Select a tail-biting trellis path

There are 2,048 possible histories and 32 outgoing transitions from each history. For target `x[i]`, history `h`, and symbol `d`, the successor is `((h<<5)|d) & 0x7ff` and the additional cost is `(x[i] - pk16((h<<5)|d))²`. Evaluate the subtraction, square, and cost accumulation separately in F32; no contraction into FMA. Use one best predecessor per successor; a strict improvement replaces the parent and the first visited parent wins a tie. Prune to the best `B` distinct histories by `(cost, history)` at each step.

* **First pass:** Start with all 2,048 histories at zero cost. Run the forward search and choose the lowest-cost terminal history (the first in the active list on a tie). This chooses a candidate wrap boundary, but its first-pass path need not close.
* **Second pass:** Start only at that boundary and constrain the final transitions to return to it. The final two symbols and the low bit of symbol 253 are fixed by the boundary. Trace back the closed path and pack its codes as in §1.

This minimizes tile error approximately in the rotated space. The default `B=128`; the CLI accepts `1..256`. A narrower beam changes the search and can change the output and quality. The internal unpruned CPU search still uses the two-pass boundary choice, so it does **not** guarantee the globally optimal circular path over all possible boundaries. For byte-for-byte agreement, match the exact floating-point operations and selection/visit order in [the native CPU encoder](native/ht_trellis.cpp): enumerate candidates in ascending history order, partition with `nth_element` only when pruning, and visit the next beam in that partition order. Sorting the top `B` would preserve the selected set but can change ties and thus the bytes.

## 3. Qwen4-35B-A3B mixed-precision profile

The main HGN identity is `qwen4-35b-a3b-ht5`. The model has hidden width 2048, 256 routed experts of FFN width 512, and 40 trunk layers: 30 with gated DeltaNet (linear attention), and 10 with full attention at zero-based layers `3,7,…,39`. The following counts are for `model.hgn` only; the [architecture planner](src/architecture.rs) is the complete tensor/name/shape map.

| Store/variant | Dtype or codec | Records | Main uses |
| --- | --- | ---: | --- |
| `0/0` | BF16 | 298 | Token embedding `[248320,2048]`, norms, routers, DeltaNet convolution/parameters, small PLE projections and native MTP parameters |
| `2/0` | F16 | 622 | Two gain records for each HT5 weight |
| `4/0` | I64 | 3 | PLE `layer_multipliers` `[3]`, `ngram_heads_offsets` `[16]`, `ngram_heads_vocab_sizes` `[16]` |
| `5/2` | Q4C-P | 103 | 60 DeltaNet A/B input projections, 40 shared-expert gate projections (not the shared expert's FFN `gate_proj`), 3 MTP tensors |
| `7/0` | Q8G64 | 260 | 242 trunk hyper-connection projections and 18 native MTP tensors |
| `11/0` | Q8S32 | 30 | Full-attention K, V and `indexer.index_qk` in the trunk |
| `16/0x130a` | HT5 `pk16` | 311 | 231 dense and 80 rank-3 expert tensors |
| | **Total** | **1627** | |

The 231 dense HT5 weights are 90 DeltaNet QKV/Z/out projections, 20 full-attention Q/O projections, 120 shared-expert FFN gate/up/down projections, and `lm_head.weight`. The 80 expert weights are one fused gate/up and one down tensor at each layer. Relative to the Qwen4 HT4 profile, the K/V tensors (`[512,2048]`) and indexer projections (`[640,2048]`) move from HT to Q8S32, removing 60 gain records as well. This does not change the MTP attention encodings. There is no Q6G64 or I4R in this profile. The main file includes the 31 native `mtp.*` records.

The HF name mapping normally removes `model.language_model.`. The two routed expert weights get the missing `.weight` suffix. `lm_head` and `mtp` are already top-level in HF. Vision names drop the outer `model.`; the vision patch kernel is flattened row-major from `[1152,3,2,16,16]` to `[1152,1536]`.

### Companion main-file encodings

For a matrix with `N` rows and `K` columns, `alignA(x)` rounds up to a multiple of `A` bytes. Scales are IEEE binary16 and little-endian unless specified. See [codec implementation](src/codec.rs) for rounding, overflow checks, and supported shape constraints.

* **BF16 (`0/0`), F16 (`2/0`), I64 (`4/0`):** Contiguous row-major little-endian elements, with no internal padding. BF16 weights are preserved when the source is already BF16; permitted F32 DeltaNet `A_log` and `dt_bias` values are converted to BF16. I64 PLE metadata is copied without a float round trip.
* **Q8S32 (`11/0`):** Requires `K % 32 == 0`. Each row is `align16(K+K/16)` bytes: `K` signed `i8` codes, then `K/32` F16 group scales, then zero padding. For each group of 32, store `F16_RNE(max(abs(x))/127)` with the division in F64. A zero stored scale gives zero codes; otherwise divide by the stored scale in F32, round ties-to-even, and clamp to `[-127,127]`. Decode `signed_code * scale`; the reader interprets the full `i8` range, requires finite nonnegative scales, and checks the padding.
* **Q8G64 (`7/0`):** Requires `K % 64 == 0`. Each row is `K+K/16` bytes: `K` unsigned bytes, followed by a `(F16 scale, F16 bias)` record per group of 64. Store `(max-min)/255` through F64 division, F32, then F16, and store the minimum as the F16 bias. Apply the stored coefficients when rounding/clamping codes to `0..255`; zero scale gives zero codes. Decode with F32 `scale.mul_add(code, bias)`.
* **Q4C-P (`5/2`):** Requires `K % 32 == 0`. A 64-byte LUT of 16 little-endian F32 entries precedes `N*K/2` bytes of row-major nibbles (even column in the low nibble). The scale plane starts at `64+align64(N*K/2)`. It has `N` rows of `align16(K/16)` bytes, with one F16 scale per group of 32, followed by zero padding. Decode `LUT[code] * scale`. This encoder searches F32 candidates `maxabs/maxabs(LUT) * [1,.95,.9,.85,.8]` rounded to finite F16. It chooses the nearest entry to `x/stored_scale` (divisor 1 if zero), with the lower code on a midpoint tie; the first candidate with minimum F64 sum of squared errors wins. The table below is this branch's fixed NF4, **not** a format requirement. None of the 103 Q4C-P tables in the published HT5 main checkpoint match it byte for byte; always read the stored table when decoding an imported checkpoint.

```text
NF4 F32 bits, in code order:
bf800000 bf3239b1 bf066b30 beca32a0 be91a24d be3d353f bdba7871 00000000
3da2faff 3e24cae3 3e7c04dd 3ead033a 3ee1a4b8 3f1007ab 3f3913b3 3f800000
```

### Required sidecars

* **PLE n-gram** (`qwen4-35b-a3b-ht4-ngram.hgn`, identity `qwen4-35b-a3b-ht4-ngram`): The `ht4` spelling is intentional for compatibility. It contains one `layers.1.ple.ngram_embedding.weight` tensor of shape `[128,1250028,128]`, encoded as FP8G (`10/0`). At file offset `320` are `20,480,458,752` row-major FP8 bytes, followed immediately by a single LE F32 scale; payload length is `20,480,458,756` bytes. For encoding, scan the whole tensor for `max_abs`, take the F32 scale `max_abs/448` (1 if all zero), divide in F32, and quantize to E4M3 with ties to even, capping magnitude at 448. For decoding, the high bit gives the sign, the next four bits the exponent (bias 7), and the low three the fraction. Exponent zero uses magnitude `fraction/512`; other exponents use `(1+fraction/8)*2^(exponent-7)`. HGN treats the `exponent=15,fraction=7` encodings as finite `±480`, not NaN. Multiply by the global F32 scale. The older `qwen4-35b-a3b-ngram.hgn` filename is recognized for import.
* **Vision** (`qwen4-35b-a3b-vision.hgn`, identity `qwen4-35b-a3b-vision`): 333 BF16 records from the matching source vision tower.
* **Assets and manifest:** The output includes the matching model configuration, tokenizer assets, and `conversion-manifest.json`. The external publisher drafter and DFlash sidecars are separate models: this converter does not generate them, and they are not substitutes for the main file, PLE table, vision tower, or its native MTP tensors.

| Generated HGN file | Planned bytes |
| --- | ---: |
| `model.hgn` | 23,409,033,216 |
| `qwen4-35b-a3b-ht4-ngram.hgn` | 20,480,459,076 |
| `qwen4-35b-a3b-vision.hgn` | 893,196,800 |

The published n-gram file is 60 bytes longer due to terminal alignment, not extra code bytes or an additional scale.

## 4. Reference vectors and validation

The [published Qwen4 HT5 checkpoint](https://huggingface.co/peonist-ai/halogen-qwen4-35b-a3b-ht5) provides a fixture independent of this encoder. Take the first 160 payload bytes of `layers.0.linear_attn.in_proj_qkv.weight` (`1022026368` absolute byte offset in the published main file). Check these values before validating a rotation or attempting inference:

| Check | Expected value |
| --- | --- |
| First 16 payload bytes, hex | `ab7b3858040e441528d78d81abd63a73` |
| SHA-256 of the packed 160-byte tile | `a9627372ec852680fbcfff2fc90587008dfb23bf330b58f8a83b810894ff1028` |
| SHA-256 of 256 decoded values as LE F16, in stream order | `6ecc538ee6fa610977e5c918d1616989b795714dc8243dcea2c93bd2cb2c50f4` |
| First state and F16 value bits (circular wrap) | `0x328b` → `0x344d` |
| State and F16 value bits at index 6 (crosses a word) | `0xdd58` → `0xbc0a` |
| F16 value bits at index 12 | `0xb8c7` |

The [independent verifier](src/verify.rs) checks source identity and payload hashes, asset bytes, file layout/padding, and decoded values. Its CPU HT decoder has independent state extraction, codebook math, and F64 inverse rotation. Squared decoded error and squared source norm support relative RMSE `sqrt(sum((W_hat-W)^2)/sum(W^2))` when the source norm is nonzero. This measures reconstruction, not perplexity, generation quality, or a claim of equal quality to the published pack. CPU/GPU byte parity should be checked at identical seed and beam. A format-compatible quantization can legitimately use different gains, codebooks for Q4C-P, and HT tile bytes from the publisher's.

## Credits

Thanks to [jtsylve](https://github.com/jtsylve) and the [hgn-spec](https://github.com/jtsylve/hgn-spec) project for the initial HGN and trellis quantization building blocks.

## 5. Build and run

Use the complete matching [Qwen4-35B-A3B source](https://huggingface.co/Qwen/Qwen4-35B-A3B), not the quantized model, to test BF16-to-HT5. The source used to derive this contract is revision `849378c8db0d4537b7c6731738147378729d8920` (`Qwen4MoeForConditionalGeneration`, `qwen4_moe`). Keep `model.safetensors.index.json` and all 33 shards. Copy the matching tokenizer files from `tokenizer-compat/` to the source root if the flat compatible files are not already there. Keep `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, and `merges.txt`; preserve optional vocab and processor assets when provided. The converter reads data, not model-repository Python code. An HGN import uses decoded F32 values, not original BF16; for a published pack without root assets use `--assets` with the matching flat config/tokenizer directory. Qwen4 GGUF is not a supported source. Nothing is silently pulled from a stock pack to complete a conversion.

The source weight payload is about 105.84 GiB. The three HGN outputs add about 41.71 GiB: allow roughly 148 GiB before tokenizer, build files, or other overhead. The converter stages and publishes the pack without clobbering; choose a nonexistent output directory outside the input directory. Open the resulting `model.hgn` explicitly in a Halogen runtime that supports this profile (0.24.0 or newer).

From the root of this repo, build either the CPU version or the L4 version. L4 is compute capability 8.9. Install a CUDA toolkit with `nvcc` and a supported host C++ compiler; the CUDA byte-oracle build accepts libstdc++ 12 or 16 and does not bypass `nvcc`'s host check. The HIP build targets `gfx1151` with libstdc++ 16; see [build constraints](build.rs).

```sh
# CPU
cargo build --release --locked

# NVIDIA L4 (alternative)
CXX=g++-12 NVCC=nvcc HGN_CUDA_ARCH=89 cargo build --release --locked --features cuda
```

```sh
BF16=/path/to/complete-qwen4-bf16
OUT=/path/to/new-ht5-output
BIN=./target/release/bf16-to-hgn

# Metadata only: no weight encoding, no output writes.
"$BIN" plan --source "$BF16" --profile ht5

# L4 conversion; omit both backend options for the CPU build.
"$BIN" convert --source "$BF16" --output "$OUT" --profile ht5 \
  --ht-backend cuda --q4cp-backend cuda --ht-beam 128 --seed 0

# Streaming content verification; omit the CUDA option for independent CPU decoding.
"$BIN" verify --source "$BF16" --output "$OUT" --decode-backend cuda
```

`inspect` also reads metadata only; `convert --dry-run` prints the plan without encoding. Select `--profile ht5` explicitly: the default is `v2`. A GPU build alone does not select GPU backends. HT, Q4C-P, and verification decoding have separate backend options. `--i4r-backend` has no work in this profile. Seed defaults to 0; `--threads` defaults to 1 and sets 1–64 native CPU HT workers. `verify` takes the profile from the generated manifest.

### GPU utilization and turnaround

`Prepare rotations` reads the HT5 inputs on CPU to compute row RMS before HT5 encoding. FP8G does a global CPU max scan and then an encode pass. BF16 copies, hashing, and most I/O also use CPU/storage. CUDA preflight can allocate scratch before HT5 starts; adding `--features cuda` without `--ht-backend cuda` does not even send the HT5 work to the device. Check the per-stage backend label and sample GPU utilization during an `HT5` encode stage, not just reported VRAM. The CUDA working-storage slab is 128 MiB plus I/O buffers, not a resident 35B model, so low VRAM occupancy can be normal even during encoding.

The [CUDA implementation](native/ht_trellis_cuda.cu) uses a persistent tile grid, radix selection with exact tie replay, and ordered F64 GPU rotations. HT5 computes `pk16` entries on device only for an exact table match; custom codebooks use the uploaded table. Conversion packs each HT5 tile on device and downloads 160 bytes rather than 256 unpacked symbols. A launch is capped at 16,384 tiles.

CUDA HT5 batches up to four gate/up pairs per call, so a `[1024,2048]` expert takes one call instead of four. During Convert passes two workers can upload and rotate the next batch on a separate CUDA stream while the current batch runs trellis search. The CPU reads, hashes and writes in source order, with at most two batches of gate/up inputs live. Down and dense matrices can also batch multiple 128-row bands within one expert, under the host value cap. Reducing the beam to 64 is a quality/speed experiment, not a byte-compatible optimization. Do not infer L4 throughput from CPU or HIP parity.

`HGN_CUDA_VRAM_MIB` controls admission of optional CUDA buffers. The default is `1024`; set `0` for single-stream workspaces, or `2048` to test a larger ceiling. At stream initialization the converter discounts 10% of total VRAM (at least 256 MiB) from free space and uses the smaller of the remaining space and this ceiling. It budgets for all base workspaces before admitting a second verifier buffer or two rotation lanes. Required allocations, CUDA runtime memory and pinned host RAM are not subject to a hard limit.

On a 24 GiB L4, compare `0`, `1024` and `2048` in separate runs with the same input, beam and backend. Record Convert and verification rates separately, peak VRAM and host memory, and compare payload hashes and verification totals. The ceiling is not preallocated: ordinary four-pair batches fit under both nonzero settings, so raising it alone need not change throughput.

### Targeted checks

```sh
cargo test --locked --lib ht5
cargo test --locked --lib q8s32
cargo test --locked --lib paired_stream_encode_and_independent_verify

# Optional: bounded metadata and expert-band checks against the published main file.
HT5_SMOKE_MODEL=/path/to/qwen4-35b-a3b-ht5.hgn \
  cargo test --locked --lib stock_ht5_expert_bands_match_independent_oracle -- --ignored

# Run on an L4 with the same toolchain as the CUDA build above.
CXX=g++-12 NVCC=nvcc HGN_CUDA_ARCH=89 \
  cargo test --release --locked --features cuda --test ht_gpu_batch \
  cuda_ht5_paired_round_trip_matches_cpu -- --ignored
```

The [GPU parity fixture](tests/ht_gpu_batch.rs) checks packed bytes and paired-band reconstruction against CPU, including nonunit gains on decode. With a supported ROCm toolchain/device, use `--features hip` and the corresponding `hip_ht5_paired_round_trip_matches_cpu` filter. These checks are small on purpose; they do not replace a complete conversion, full-source verification, or model-quality evaluation.
