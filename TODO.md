# CUDA optimization TODO

Proposals only, in suggested trial order. Measure each change independently on the same GPU and input. Keep the existing beam, encoded bytes, source hashes, and verification results unchanged.

## 1. Potential HT5 quantization optimizations

Focus on `layers.0.mlp.experts.gate_up_proj.weight` during **Convert passes**, not Prepare rotations. The reported baseline is about 9.2 million values/s at beam 128. Treat 12 million values/s as a target, not a prediction.

- [ ] **Simplify full-bin selection.** When the cutoff bin is selected in full, use one keep mask instead of tracking separate lower and equal ranks. Retain the exact tie path for partial bins.
- [x] **Reduce histogram bank conflicts.** Profile the eight-bin-per-lane scan and compare padded or reordered bins against the current layout.
- [x] **Replace parent lists with bitmaps.** Try one 32-bit mask per HT5 group. Preserve original parent order for equal-cost decisions.
- [x] **Reconstruct previous candidates on demand.** Compare the cost of saving prior candidates every step with rebuilding them only when a surviving tie needs exact replay.
- [x] **Finish small radix selections in one warp.** Measure whether fewer block-wide barriers offset the cost of gathering the remaining candidates.
- [x] **Specialize beam 128.** Compare register use, spills, occupancy, and throughput while retaining the generic kernel for all other supported beams.
- [x] **Pack traceback entries into 16 bits.** Use eight bits for the parent index and five for the symbol. Check beam 256, partial closure, and tie-heavy inputs against CPU output.

## 2. Optimizations using more VRAM

Start with HT4/HT5 CUDA verification. Measure end-to-end throughput, transfer volume, GPU idle time, and peak device and pinned host memory. Increase the budget only when it improves throughput.

- [x] **Upload paired gate/up payloads once.** Decode both projections from the same device buffer, with their respective rotation vectors and tile offsets.
- [x] **Batch verification across experts.** Start with all bands of one expert, then try multiple experts. Preserve expert-specific scales, source hashing order, and sequential FP64 error accumulation.
- [ ] **Overlap verification with transfers and CPU checks.** Try two buffers, pinned host staging, CUDA streams, and completion events. Test a third buffer only if the GPU still waits for work.
- [ ] **Keep reusable rotation vectors on device.** Reuse unchanged vectors across batches without carrying stale scales across experts or tensors.
- [ ] **Pipeline quantization on device.** Build on existing CPU read-ahead by staging and rotating the next batch while the current batch runs trellis search. Keep output writes ordered.
- [ ] **Tune an adaptive VRAM budget.** Compare current allocations with 1 GiB and 2 GiB budgets on a 24 GiB L4. Leave headroom for other workloads and retain a low-memory path.
