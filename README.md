# Spark Qwen4

An independent research foundation for a native implementation of
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on one DGX Spark.
**This initial milestone is not an inference engine.** It provides a
dependency-free CPU cache planner and synthetic causal sparse-attention oracle.
No weights, model code, private benchmark outputs or GPU execution are included.

## Architecture to investigate

Qwen4 is a multimodal MoE model. Its language stack has 40 layers in 10 groups;
each group has three Gated DeltaNet layers and one Qwen Sparse Attention (QSA)
layer, each paired with an MoE. The model card gives approximate parameter
groups of 35 billion main (approximately 3 billion active), 20 billion n-gram
embedding, and 2 billion multi-token prediction (MTP) parameters. These are
rounded figures, not tensor-index counts.

Pinned text configuration:

| Operation | Configuration |
|---|---|
| Gated DeltaNet | 30 layers; 16 key and 32 value heads, widths 128; convolution width 4 |
| QSA | 10 layers; 16 query and 2 KV heads, width 256; rotary width 64 |
| QSA indexer | 4 query heads, 1 shared key head, width 128; compression ratio 4 |
| Sparse budget | 512 blocks of 4 tokens, up to 2,048 tokens |
| MoE | 256 routed experts, 8 selected per token, 1 shared expert |
| Gated residual | 4 branches, bottleneck rank 256 |
| Per-layer n-gram embedding (PLE) | layer ID 2; bigram/trigram vocabulary base 10,000,000 |
| Context configuration | 1,048,576 tokens |

The model also has a vision encoder and a one-layer MTP module. These are
future work, not implemented here. The public model card notes a 2026-12-07
MTP update; preserve matching weights, tokenizer, configs and MTP revision
when comparing engines.

The target GB10 Grace Blackwell platform has an Arm64 CPU, GPU and a 128 GB
shared memory pool per NVIDIA. Shared memory is not dedicated GPU RAM.

## First milestone (Python 3.11+, CPU only)

```sh
python3 qwen4_reference.py plan --tokens 262144
python3 qwen4_reference.py plan --tokens 1048576 --kv-bytes 1 --ple-resident-percent 25
python3 qwen4_reference.py oracle
python3 -m unittest discover -s tests -v
```

The second command is a **hypothetical precision and residency scenario**,
not proof of FP8, offload support or usable context. The planner emits
integer bytes, assumptions, exclusions and `hardware_fit: not_assessed`.

For batch B, sequence length T and block size 4, the logical payload is:

- Main, PLE and MTP weight groups are computed separately from the model card's
  rounded counts. The optional PLE percentage changes only the hypothetical
  resident byte count, not the underlying checkpoint size. No disk throughput,
  staging or allocator behavior is estimated.
- Historical KV: B × 10 × T × 2 (K and V) × 2 KV heads × 256 × KV bytes.
  The 2,048-token QSA access budget does **not** establish that older KV can be
  evicted. The planner therefore retains all historical KV.
- Compressed indexer-key shape hypothesis: B × 10 × ceil(T/4) × 1 × 128 ×
  indexer bytes.
- Recurrent linear-state matrix hypothesis: B × 30 × 32 × 128² × state bytes,
  with logical repeated key heads associated with each value head.
- Linear convolution history hypothesis: B × 30 × 4 ×
  (2 × 16 + 32) × 128 × 2 bytes (assumed BF16 history).

These are simplified payloads, not verified runtime layouts. QSA indexer
scoring, MTP KV, vision runtime, quantization metadata, workspace, paging,
scales, offload staging, driver and host memory are excluded. The sum of listed
assumed resident payloads is not a prediction of device fit.

The `oracle` command starts with synthetic, externally supplied scores for three
blocks. A future block has the highest score; the query is not allowed to
attend to it. The selector keeps earlier valid blocks within the budget,
truncates a partial current block, and uses a fixed tie rule. Stable scaled
dot-product attention over the selected tokens gives an independently
checkable numerical result. This does **not** reproduce the learned QSA
indexer, compressed key construction, exact tie-breaking, rotary position
embedding or Gated DeltaNet. It checks the causal and bounded gather contract.

## Milestones towards a native engine

1. **Provenance and format.** Pin complete safetensors metadata and tokenizer
   revision, verify shapes, hashes and licenses without executing model
   supplied code. Account for per-layer embedding and separate MTP and vision
   tensors. Reject malformed metadata and unexpected shapes.
2. **CPU reference.** Build exact small-tensor oracles for the gated delta update,
   convolution, key compression, index score and block gather; test causal
   padding and decode boundary cases. Add MoE expert routing and gated residual
   branch mixing; then PLE hashing/lookup/convolution and MTP verification.
   Check logits and intermediate tensors against a separately reviewed upstream
   implementation on fixed synthetic token IDs.
3. **Native kernels.** Design C++/CUDA kernels for GB10, including recurrent
   delta updates, indexer scoring/sparse gathering and grouped expert matmuls.
   Check accumulation precision, numerical error, deterministic state and
   partial blocks before fusing. Profile memory traffic and offload strategy;
   do not assume peak performance.
4. **Engine.** Add bounded cache allocation, deterministic scheduler, reviewed
   tokenizer/control-token handling and sampling. Implement text-only first;
   add multimodal and speculative MTP only after reference correctness and
   accepted-token equivalence. Keep unsupported modes explicit. Ensure
   cancellation, invalid-input limits and cache lifecycle invariants.
5. **Controlled baseline.** Compare native to vLLM only after correctness on
   an authorized isolated Spark.

## Controlled baseline plan (no GPU results yet)

The public [local-llm-lab example](https://github.com/tbols2721/local-llm-lab/tree/ee0710c8a224118f334a96a87025d749d4fa5751/file.qwen4-35b-a3b)
records a container digest, BF16 weights, FP8 KV, PLE disk offload, batch limit
one and MTP speculative configuration. It also requests remote model code;
do not execute it here. A pinned digest is not an independent security review.

Record exact model/tokenizer/config and MTP hashes; engine/runtime/kernel
versions, machine, available and measured memory, and thermal/power conditions.
Match token IDs, sampling (including greediness), precision, context, batch,
KV format and enabled options. Begin with deterministic correctness tests at
small lengths. Compare cold initialization separately from warmed prefill
and decode. Measure uncached first, then prefix cache and offload in separate
matched trials. Turn speculative MTP off for the initial apples-to-apples test;
if later enabled, report accepted tokens and correctness separately. Use fixed
synthetic inputs and paired runs over increasing sequence lengths, honor memory
limits and record failed/unsupported trials.

Record TTFT, prefill/decode tokens per second, end-to-end latency, peak observed
memory, offload traffic, and failure rate. Report sample sizes, medians and
dispersion rather than an isolated best run. Consult
[vLLM benchmark documentation](https://docs.vllm.ai/en/latest/cli/bench/serve/).
No throughput, device fit or equivalence results are claimed.

## Source provenance

- [Qwen4 official repository](https://github.com/QwenLM/Qwen4).
- [Official Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- [Pinned configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json),
  reviewed 2026-12-31. This revision agrees with the public baseline's
  `revision.txt`. The card is a floating document; its approximate parameter
  figures are not asserted as exact checkpoint counts.
- [DGX Spark hardware overview](https://docs.nvidia.com/dgx/dgx-spark/hardware.html).
- [Public local-llm-lab exact example](https://github.com/tbols2721/local-llm-lab/tree/ee0710c8a224118f334a96a87025d749d4fa5751/file.qwen4-35b-a3b).

Independent research, no Qwen/NVIDIA affiliation or endorsement. The upstream
model card lists Apache-2.0; its license applies to the upstream artifacts
under their terms, not automatically to this project. No weights or
third-party model source are distributed here, and no new general
redistribution license for this repository source is asserted.

## Verification

Read-only CI checks the tracked source inventory and syntax, scans the
committed snapshot using checksum-pinned redacted Gitleaks 8.30.1 without
repository allowlists, and runs CPU tests and real CLI subprocesses. There
are no third-party Python dependencies to audit in this milestone. These
checks do not establish complete security coverage or GPU support.
