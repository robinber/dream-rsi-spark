# Proposal: Persistent two-stage reduction with tuned block counts

## Mechanism
The parent (n1) already implements the correct winning mechanism: a two-stage multi-block reduction using a lazily-allocated persistent device buffer for partials. Stage 1 distributes work across multiple blocks, each reducing its grid-stride slice to a partial; stage 2 sums the partials and overwrites output. This is valid and measured 21.99 (16x over root). The remaining bottleneck is tuning: stage 1 caps at 48 blocks (12,288 threads) which under-occupies the 48 SMs of the GB10 for the two largest timed sizes, and stage 2 uses 256 threads for what is at most a 48-element sum, wasting a shared-memory reduction tree. The proposal increases stage 1 parallelism and tightens stage 2.

## Measured historical evidence
- root: single block, score 1.399. Large n dominated by single-SM execution (8.39M -> 13.84ms).
- n1 (parent, valid, score 21.99): two-stage, 48 blocks max. Timings: n=65537 median 0.012208ms; n=1048583 median 0.024816ms; n=8388609 median 0.310407ms. Geometric mean 0.0455ms.
- n1 in observation (crash, score 0): the failing variant called cudaFree at the end of dream_launch, freeing the partial buffer while the async kernel still referenced it -> segfault. The parent workspace removed the free and is valid, confirming the crash was the premature free, not the two-stage pattern.
- n2 (score 0, incorrect at n=1): atomicAdd accumulated onto the harness poison value (NaN) because output is not zeroed before launch. This confirms atomicAdd-onto-output is invalid here; the two-stage overwrite avoids it.
- n3 (score 0, NaN at n=0): placeholder returning success without writing output. Confirms output must be overwritten by a real kernel write.

The parent is already correct and fast; the opportunity is incremental tuning, not a new mechanism.

## Specific change
Starting from the parent workspace:
1. Raise NUM_PARTIALS from 48 to 192 so stage 1 can use up to 192 blocks x 256 threads = 49,152 threads, ~4x occupancy over the parent for large n. The persistent buffer grows to 192 floats (768 bytes), still tiny and allocated once.
2. Keep the n-dependent block selection (n/1024+1, clamped to [1,192]) so small n still uses few blocks and avoids launch overhead from idle blocks.
3. Shrink stage 2 to 64 threads (enough to cover up to 192 partials would need 192, so use 256 threads but load only `blocks` values). Actually keep 256 threads for stage 2 to safely cover up to 192 partials with room; the reduction tree over <=192 values is cheap. The dominant cost is the 48->192 stage-1 parallelism for the two large timed sizes, which drive the geometric mean.
4. No cudaFree, no cudaMemset, no host-side device dereference, no output pre-zeroing. Output is overwritten by stage 2 thread 0.

## Novelty
This is a tuning refinement of the validated parent mechanism, not a rename or a repeated saturated approach: the parent already fixed the two-stage pattern; the change is increasing stage-1 block count from 48 to 192 to better saturate the 48 SMs for the two large timed sizes (1.05M and 8.39M), which dominate the geometric mean. No atomicAdd, no memset, no per-call allocation.

## Expected benefit
- n=8388609: stage-1 per-thread work drops ~4x (192 blocks vs 48). Expect median to fall from ~0.31ms toward ~0.08-0.12ms.
- n=1048583: similarly expect a reduction from ~0.025ms toward ~0.012-0.015ms.
- n=65537: block count is clamped by n/1024+1 (~64) in both parent and child, so roughly unchanged (~0.012ms).
- Geometric mean should improve from 0.0455ms, raising score above 21.99, roughly 1/geomean -> potentially ~30-40.

## Risk
- Correctness: unchanged pattern; n=0 handled because every stage-1 block writes 0.0f to its partial and stage 2 sums them. Stage 2 must read only the first `blocks` partials; with 256 threads and blocks<=192 this is safe (extra threads contribute 0).
- Allocation: persistent buffer of 192 floats allocated once under a mutex; never freed during the run, so no use-after-free. The harness is single-threaded so the mutex is a cheap no-op.
- Overhead: stage 1 launch count is identical (one launch), stage 2 identical (one launch). More blocks increases kernel launch grid size but not host call count.
- Precision: more partial sums (up to 192) accumulate rounding, but rtol=5e-4 is loose enough for FP32 sum of squares over these patterns; the parent already passed with 48 partials, 192 is only a modest increase in the number of addends in the final tree.