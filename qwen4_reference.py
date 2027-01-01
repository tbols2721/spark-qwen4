"""Offline arithmetic for Qwen4 cache payloads and a synthetic block-selection oracle."""
from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence

MODEL = "Qwen/Qwen4-35B-A3B"
MAX_CONTEXT = 1_048_576
# Model card rounds each group; this is not a checkpoint tensor count.
MAIN_PARAMETERS = 35_000_000_000
PLE_PARAMETERS = 20_000_000_000
MTP_PARAMETERS = 2_000_000_000
SPARSE_LAYERS = 10
LINEAR_LAYERS = 30
KV_HEADS = 2
ATTENTION_HEAD_DIM = 256
INDEXER_KEY_HEADS = 1
INDEXER_HEAD_DIM = 128
BLOCK_SIZE = 4
ATTENTION_TOKEN_BUDGET = 2048
LINEAR_VALUE_HEADS = 32
LINEAR_KEY_HEADS = 16
LINEAR_HEAD_DIM = 128
CONV_KERNEL = 4


def _integer(name: str, value: int, low: int, high: int) -> None:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")


def plan(tokens: int, batch: int = 1, weight_bits: int = 16, kv_bytes: int = 2,
         state_bytes: int = 4, indexer_bytes: int = 2, ple_resident_percent: int = 100) -> dict:
    """Report modeled payloads; do not assume sparse attention evicts old KV."""
    _integer("tokens", tokens, 1, MAX_CONTEXT)
    _integer("batch", batch, 1, 64)
    _integer("ple_resident_percent", ple_resident_percent, 0, 100)
    for name, value, choices in [
        ("weight_bits", weight_bits, (4, 8, 16, 32)),
        ("kv_bytes", kv_bytes, (1, 2, 4)),
        ("state_bytes", state_bytes, (2, 4)),
        ("indexer_bytes", indexer_bytes, (1, 2, 4)),
    ]:
        if type(value) is not int or value not in choices:
            raise ValueError(f"{name} must be one of {choices}")

    packed = lambda n: (n * weight_bits + 7) // 8
    main_weights, ple_weights, mtp_weights = map(packed, (MAIN_PARAMETERS, PLE_PARAMETERS, MTP_PARAMETERS))
    resident_ple = (ple_weights * ple_resident_percent + 99) // 100
    blocks = (tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
    full_kv = batch * SPARSE_LAYERS * tokens * 2 * KV_HEADS * ATTENTION_HEAD_DIM * kv_bytes
    indexer = batch * SPARSE_LAYERS * blocks * INDEXER_KEY_HEADS * INDEXER_HEAD_DIM * indexer_bytes
    # Hypothesis: one 128x128 recurrent matrix per value head; GQA key
    # expansion is represented in this logical shape, not an allocator trace.
    state = batch * LINEAR_LAYERS * LINEAR_VALUE_HEADS * LINEAR_HEAD_DIM**2 * state_bytes
    conv_channels = (2 * LINEAR_KEY_HEADS + LINEAR_VALUE_HEADS) * LINEAR_HEAD_DIM
    conv = batch * LINEAR_LAYERS * CONV_KERNEL * conv_channels * 2  # assumed BF16 history
    return {
        "kind": "analytical_payload_estimate_not_measurement",
        "model": MODEL, "tokens_per_sequence": tokens, "batch": batch,
        "assumptions": {"weight_bits": weight_bits, "kv_bytes": kv_bytes, "state_bytes": state_bytes,
                        "indexer_bytes": indexer_bytes, "ple_resident_percent": ple_resident_percent,
                        "conv_history_bytes": 2, "rounded_parameter_counts": True},
        "weight_payload_bytes": {"main_approx": main_weights, "ple_approx": ple_weights,
                                 "mtp_approx": mtp_weights, "resident_ple_hypothesis": resident_ple},
        "attention_work_bound_per_query": {"stored_blocks": blocks,
                                           "selected_blocks_at_most": min(blocks, ATTENTION_TOKEN_BUDGET // BLOCK_SIZE),
                                           "selected_tokens_at_most": min(tokens, ATTENTION_TOKEN_BUDGET)},
        "cache_payload_bytes": {"full_historical_kv": full_kv, "indexer_key_hypothesis": indexer,
                                "linear_recurrent_hypothesis": state,
                                "linear_convolution_hypothesis": conv},
        "sum_of_listed_assumed_resident_payloads": main_weights + resident_ple + mtp_weights + full_kv + indexer + state + conv,
        "excluded": ["vision runtime", "MTP cache and activations", "page padding and scales",
                     "host/OS/driver", "workspace and offload staging", "indexer query and scoring scratch"],
        "hardware_fit": "not_assessed",
    }


def select_tokens(scores: Sequence[float], query_index: int, sequence_length: int,
                  budget: int = ATTENTION_TOKEN_BUDGET, block_size: int = BLOCK_SIZE) -> tuple[int, ...]:
    """Synthetic selection from supplied block scores; not Qwen's learned indexer.

    Only causal blocks can be selected. The final block is truncated at the
    query; ties favor lower block IDs for reproducible tests.
    """
    _integer("sequence_length", sequence_length, 1, MAX_CONTEXT)
    _integer("query_index", query_index, 0, sequence_length - 1)
    _integer("block_size", block_size, 1, 64)
    _integer("budget", budget, block_size, ATTENTION_TOKEN_BUDGET)
    if budget % block_size:
        raise ValueError("budget must be a multiple of block_size")
    blocks = (sequence_length + block_size - 1) // block_size
    if not isinstance(scores, (list, tuple)) or len(scores) != blocks:
        raise ValueError("one score is required per sequence block")
    if any(type(x) not in (float, int) or not math.isfinite(x) for x in scores):
        raise ValueError("scores must be finite numbers")
    causal = query_index // block_size + 1
    selected = sorted(range(causal), key=lambda i: (-scores[i], i))[:budget // block_size]
    return tuple(token for block in sorted(selected)
                 for token in range(block * block_size, min((block+1)*block_size, query_index+1)))


def _vector(name: str, values: Sequence[float]) -> tuple[float, ...]:
    if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= 64:
        raise ValueError(f"{name}: expected 1–64 elements")
    if any(type(x) not in (float, int) or not math.isfinite(x) for x in values):
        raise ValueError(f"{name}: finite numbers required")
    return tuple(float(x) for x in values)


def selected_attention(query: Sequence[float], keys: Sequence[Sequence[float]],
                       values: Sequence[Sequence[float]], indices: Sequence[int]) -> tuple[float, ...]:
    """Stable scaled dot-product attention over a tiny explicitly selected set."""
    q = _vector("query", query)
    if (not isinstance(keys, (tuple, list)) or not isinstance(values, (tuple, list))
            or len(keys) != len(values) or not 1 <= len(keys) <= 4096):
        raise ValueError("keys and values must have the same bounded length")
    if not isinstance(indices, (tuple, list)) or not 1 <= len(indices) <= min(2048, len(keys)):
        raise ValueError("bounded nonempty indices required")
    # Check bounds/types before set conversion so malformed input fails cleanly.
    for i in indices:
        _integer("index", i, 0, len(keys)-1)
    if len(set(indices)) != len(indices):
        raise ValueError("duplicate token indices")
    chosen_keys = [_vector("key", keys[i]) for i in indices]
    chosen_values = [_vector("value", values[i]) for i in indices]
    if any(len(k) != len(q) for k in chosen_keys) or any(len(v) != len(chosen_values[0]) for v in chosen_values):
        raise ValueError("dimension mismatch")
    try:
        logits = [math.fsum(a*b for a,b in zip(q,k)) / math.sqrt(len(q)) for k in chosen_keys]
        if not all(math.isfinite(x) for x in logits):
            raise ValueError("nonfinite logit")
        peak = max(logits)
        weights = [math.exp(x-peak) for x in logits]
        total = math.fsum(weights)
        out = tuple(math.fsum((w/total) * value[j] for w,value in zip(weights,chosen_values))
                    for j in range(len(chosen_values[0])))
    except (OverflowError, ValueError) as exc:
        raise ValueError("nonfinite attention arithmetic") from exc
    if not all(math.isfinite(x) for x in out):
        raise ValueError("nonfinite attention output")
    return out


def oracle() -> dict:
    # A future block has the highest score, but it cannot enter the causal set.
    ids = select_tokens([2, 3, 99], query_index=6, sequence_length=12, budget=4)
    keys = [[0.0] for _ in range(12)]
    values = [[float(i)] for i in range(12)]
    attention = selected_attention([1.0], keys, values, ids)
    return {"kind": "synthetic_block_selection_not_model_output",
            "query_index": 6, "selected_token_indices": ids,
            "attention_output": attention, "future_tokens_selected": any(i>6 for i in ids)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    calc = commands.add_parser("plan", help="estimate listed payload bytes")
    calc.add_argument("--tokens", type=int, required=True)
    calc.add_argument("--batch", type=int, default=1)
    calc.add_argument("--weight-bits", type=int, default=16, choices=(4, 8, 16, 32))
    calc.add_argument("--kv-bytes", type=int, default=2, choices=(1, 2, 4))
    calc.add_argument("--state-bytes", type=int, default=4, choices=(2, 4))
    calc.add_argument("--indexer-bytes", type=int, default=2, choices=(1, 2, 4))
    calc.add_argument("--ple-resident-percent", type=int, default=100)
    commands.add_parser("oracle", help="show bounded causal block selection")
    args = p.parse_args(argv)
    try:
        result = (oracle() if args.command == "oracle" else
                  plan(args.tokens, args.batch, args.weight_bits, args.kv_bytes,
                       args.state_bytes, args.indexer_bytes, args.ple_resident_percent))
    except (ValueError, OverflowError) as exc:
        p.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
