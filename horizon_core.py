from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class Gemma4ArchSpec:
    model_id: str
    num_hidden_layers: int
    global_layer_indices: tuple[int, ...]
    unique_global_kv_layers: tuple[int, ...]
    num_attention_heads: int
    num_global_kv_heads: int
    global_head_dim: int
    sliding_window: int
    max_position_embeddings: int
    attention_k_eq_v: bool
    partial_rotary_factor: float
    global_rope_theta: float
    sliding_rope_theta: float
    weights_bf16_gb: float


GEMMA4_26B_A4B_SPEC = Gemma4ArchSpec(
    model_id="google/gemma-4-26B-A4B-it",
    num_hidden_layers=30,
    global_layer_indices=(5, 11, 17, 23, 29),
    unique_global_kv_layers=(5, 11, 17, 23, 29),
    num_attention_heads=16,
    num_global_kv_heads=2,
    global_head_dim=512,
    sliding_window=1024,
    max_position_embeddings=262144,
    attention_k_eq_v=True,
    partial_rotary_factor=0.25,
    global_rope_theta=1_000_000.0,
    sliding_rope_theta=10_000.0,
    weights_bf16_gb=52.0,
)

GEMMA4_E4B_SPEC = Gemma4ArchSpec(
    model_id="google/gemma-4-E4B-it",
    num_hidden_layers=42,
    global_layer_indices=(5, 11, 17, 23, 29, 35, 41),
    unique_global_kv_layers=(5, 11, 17, 23),
    num_attention_heads=8,
    num_global_kv_heads=2,
    global_head_dim=512,
    sliding_window=512,
    max_position_embeddings=131072,
    attention_k_eq_v=False,
    partial_rotary_factor=0.25,
    global_rope_theta=1_000_000.0,
    sliding_rope_theta=10_000.0,
    weights_bf16_gb=16.0,
)

GEMMA4_31B_SPEC = Gemma4ArchSpec(
    model_id="google/gemma-4-31B-it",
    num_hidden_layers=60,
    global_layer_indices=(5, 11, 17, 23, 29, 35, 41, 47, 53, 59),
    unique_global_kv_layers=(5, 11, 17, 23, 29, 35, 41, 47, 53, 59),
    num_attention_heads=32,
    num_global_kv_heads=4,
    global_head_dim=512,
    sliding_window=1024,
    max_position_embeddings=262144,
    attention_k_eq_v=True,
    partial_rotary_factor=0.25,
    global_rope_theta=1_000_000.0,
    sliding_rope_theta=10_000.0,
    weights_bf16_gb=62.0,
)

MODEL_SPECS: dict[str, Gemma4ArchSpec] = {
    GEMMA4_26B_A4B_SPEC.model_id: GEMMA4_26B_A4B_SPEC,
    GEMMA4_E4B_SPEC.model_id: GEMMA4_E4B_SPEC,
    GEMMA4_31B_SPEC.model_id: GEMMA4_31B_SPEC,
}


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CounterRng:
    def __init__(self, seed: str) -> None:
        self._seed = seed.encode("utf-8")
        self._counter = 0

    def next_u64(self) -> int:
        payload = self._seed + b":" + struct.pack(">Q", self._counter)
        self._counter += 1
        return struct.unpack(">Q", hashlib.sha256(payload).digest()[:8])[0]

    def randint(self, low: int, high: int) -> int:
        span = high - low + 1
        if span <= 0:
            raise ValueError(f"Invalid range [{low}, {high}]")
        return low + (self.next_u64() % span)

    def choice(self, items: Sequence[Any]) -> Any:
        return items[self.next_u64() % len(items)]

    def shuffle(self, items: list[Any]) -> list[Any]:
        out = list(items)
        for idx in range(len(out) - 1, 0, -1):
            swap = self.next_u64() % (idx + 1)
            out[idx], out[swap] = out[swap], out[idx]
        return out


def compute_proportional_rope_inv_freq(
    head_dim: int = 512,
    partial_rotary_factor: float = 0.25,
    rope_theta: float = 1_000_000.0,
) -> np.ndarray:
    rope_angles = int(partial_rotary_factor * head_dim // 2)
    half_dim = head_dim // 2
    exponents = np.arange(0, 2 * rope_angles, 2, dtype=np.float64) / float(head_dim)
    inv_freq_rotated = 1.0 / (rope_theta**exponents)
    inv_freq = np.zeros(half_dim, dtype=np.float64)
    inv_freq[:rope_angles] = inv_freq_rotated
    return inv_freq


def neox_nope_dim_mask(head_dim: int = 512, partial_rotary_factor: float = 0.25) -> np.ndarray:
    rope_angles = int(partial_rotary_factor * head_dim // 2)
    half_dim = head_dim // 2
    mask = np.ones(head_dim, dtype=bool)
    mask[:rope_angles] = False
    mask[half_dim : half_dim + rope_angles] = False
    return mask


def audit_proportional_rope(
    head_dim: int = 512,
    partial_rotary_factor: float = 0.25,
    rope_theta: float = 1_000_000.0,
) -> dict[str, Any]:
    inv_freq = compute_proportional_rope_inv_freq(
        head_dim=head_dim,
        partial_rotary_factor=partial_rotary_factor,
        rope_theta=rope_theta,
    )
    nonzero = inv_freq[inv_freq > 0.0]
    min_nonzero = float(nonzero[-1])
    max_nonzero = float(nonzero[0])
    max_wavelength = float(2.0 * math.pi / min_nonzero)
    min_wavelength = float(2.0 * math.pi / max_nonzero)
    nope_mask = neox_nope_dim_mask(head_dim=head_dim, partial_rotary_factor=partial_rotary_factor)
    return {
        "head_dim": head_dim,
        "partial_rotary_factor": partial_rotary_factor,
        "rope_theta": rope_theta,
        "rotated_pairs": int(nonzero.size),
        "nope_pairs": int(inv_freq.size - nonzero.size),
        "rotated_dims": int(head_dim - int(nope_mask.sum())),
        "nope_dims": int(nope_mask.sum()),
        "nope_fraction": float(nope_mask.mean()),
        "min_nonzero_inv_freq": min_nonzero,
        "max_wavelength_tokens": max_wavelength,
        "min_wavelength_tokens": min_wavelength,
        "passes_horizon_thesis": bool(max_wavelength < 1024.0),
    }


def project_compute_and_memory(
    spec: Gemma4ArchSpec,
    lengths: Sequence[int],
    bf16_tflops_effective: float = 225.0,
) -> dict[str, Any]:
    n_kv_layers = len(spec.unique_global_kv_layers)
    n_global_layers = len(spec.global_layer_indices)
    bytes_per_tok_separate_bf16 = n_kv_layers * 2 * spec.num_global_kv_heads * spec.global_head_dim * 2
    bytes_per_tok_compact_kv_bf16 = (
        int(n_kv_layers * spec.num_global_kv_heads * 640 * 2)
        if spec.attention_k_eq_v
        else bytes_per_tok_separate_bf16
    )
    bytes_per_tok_k_only_bf16 = n_kv_layers * spec.num_global_kv_heads * spec.global_head_dim * 2

    projections: list[dict[str, Any]] = []
    for seq_len in lengths:
        attn_flops = 2.0 * (float(seq_len) ** 2) * spec.num_attention_heads * spec.global_head_dim * n_global_layers
        prefill_seconds_h200 = attn_flops / (bf16_tflops_effective * 1e12)
        prefill_seconds_b200 = prefill_seconds_h200 / 2.2
        projections.append(
            {
                "length": int(seq_len),
                "ratio_over_trained": round(seq_len / spec.max_position_embeddings, 2),
                "global_kv_separate_bf16_gb": round((seq_len * bytes_per_tok_separate_bf16) / (1024**3), 2),
                "global_kv_compact_bf16_gb": round((seq_len * bytes_per_tok_compact_kv_bf16) / (1024**3), 2),
                "global_kv_k_only_bf16_gb": round((seq_len * bytes_per_tok_k_only_bf16) / (1024**3), 2),
                "global_kv_fp8_separate_gb": round((seq_len * bytes_per_tok_separate_bf16 * 0.5) / (1024**3), 2),
                "global_attn_flops": attn_flops,
                "est_prefill_min_h200": round(prefill_seconds_h200 / 60.0, 2),
                "est_prefill_min_b200": round(prefill_seconds_b200 / 60.0, 2),
            }
        )
    return {
        "model_id": spec.model_id,
        "weights_bf16_gb": spec.weights_bf16_gb,
        "bytes_per_tok_separate_bf16": bytes_per_tok_separate_bf16,
        "bytes_per_tok_compact_kv_bf16": bytes_per_tok_compact_kv_bf16,
        "bytes_per_tok_k_only_bf16": bytes_per_tok_k_only_bf16,
        "lengths": projections,
    }


def horizon_scale_np(positions: np.ndarray, alpha: float, l0: int) -> np.ndarray:
    pos = np.asarray(positions, dtype=np.float64)
    ratio = (pos + 1.0) / float(l0)
    return np.where(ratio > 1.0, 1.0 + alpha * np.log(np.maximum(ratio, 1.0)), 1.0)


def apply_horizon_np(
    q: np.ndarray,
    positions: np.ndarray,
    alpha: float,
    l0: int,
    scope: str = "all_dims",
    partial_rotary_factor: float = 0.25,
) -> np.ndarray:
    if scope not in ("all_dims", "nope_only"):
        raise ValueError(f"Unsupported HORIZON scope: {scope}")
    pos = np.asarray(positions, dtype=np.int64)
    active = (pos + 1) > l0
    if not np.any(active):
        return q.copy()
    scale = horizon_scale_np(pos, alpha=alpha, l0=l0)
    out = q.copy()
    active_idx = np.nonzero(active)[0]
    if scope == "all_dims":
        scaled = (q[active_idx].astype(np.float64) * scale[active_idx, None, None]).astype(q.dtype)
        out[active_idx] = scaled
    else:
        head_dim = q.shape[-1]
        nope_mask = neox_nope_dim_mask(head_dim=head_dim, partial_rotary_factor=partial_rotary_factor)
        scaled = q[active_idx].astype(np.float64)
        scaled[:, :, nope_mask] *= scale[active_idx, None, None]
        out[active_idx] = scaled.astype(q.dtype)
    return out


def analytic_alpha_from_margin(mean_logit_margin: float) -> float:
    if mean_logit_margin <= 0.0:
        raise ValueError("mean_logit_margin must be strictly positive")
    return 1.0 / mean_logit_margin


def attention_entropy_bits(attn_weights: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(attn_weights, dtype=np.float64), 1e-12, 1.0)
    return -np.sum(clipped * np.log(clipped), axis=-1)


def entropy_log_slope(context_lengths: Sequence[int], entropies: Sequence[float]) -> float:
    x = np.log(np.asarray(context_lengths, dtype=np.float64))
    y = np.asarray(entropies, dtype=np.float64)
    if x.size < 2:
        return 0.0
    slope, _ = np.polyfit(x, y, 1)
    return float(slope)


CAL_PREFIX_WORDS = (
    "amber", "basalt", "cedar", "delta", "ember", "flint", "grove", "harbor",
    "ivory", "jasper", "kelp", "linden", "maple", "nectar", "ochre", "pebble",
    "quartz", "ripple", "spruce", "thistle", "umber", "velvet", "willow", "zephyr",
)

CAL_SUFFIX_WORDS = (
    "anvil", "beacon", "cairn", "drift", "easel", "fjord", "glade", "hearth",
    "inlet", "jetty", "knoll", "ledge", "marsh", "niche", "orbit", "plume",
    "quill", "ridge", "shoal", "taper", "vault", "weir", "yoke", "zenith",
)

TEST_PREFIX_WORDS = (
    "alder", "bracken", "cobalt", "dusk", "ermine", "fennel", "garnet", "heather",
    "indigo", "juniper", "kestrel", "lichen", "marrow", "nickel", "osprey", "pewter",
    "quince", "russet", "saffron", "tarn", "urchin", "verbena", "wren", "yarrow",
)

TEST_SUFFIX_WORDS = (
    "arbor", "barge", "citadel", "derrick", "estuary", "foundry", "granary", "hospice",
    "isthmus", "kiln", "lantern", "mill", "nave", "orchard", "parapet", "quarry",
    "rotunda", "silo", "trestle", "viaduct", "wharf", "yard", "cistern", "belvedere",
)

SYNTHETIC_PARAGRAPHS = (
    "The coastal survey vessel anchored outside the breakwater at dawn while engineers checked tide gauges and logged barometric pressure readings across the northern channel.",
    "During the autumn inventory the municipal archivist cataloged brass compasses, linen ledger books, and meteorological charts recovered from the old customs warehouse.",
    "Geologists examining the basalt ridge noted thin veins of feldspar interleaved with weathered sandstone strata formed during an ancient inland sea regression.",
    "At the botanical station volunteers weighed dried seed pods, labeled glass specimen jars, and recorded overnight frost temperatures in the glasshouse annex.",
    "Railway dispatchers along the mountain corridor revised freight schedules after heavy timber shipments filled every siding between the lower gorge and the summit tunnel.",
    "In the restoration workshop apprentices mixed linseed oil varnish, planed seasoned ash planks, and fitted bronze hinges onto three surviving library cabinets.",
    "Astronomers calibrating the hilltop transit circle compared sidereal clock drift against telegraph time signals transmitted hourly from the coastal observatory.",
    "Hydraulic inspectors walked the stone aqueduct from the reservoir spillway to the lower cistern, noting mortar seams that required lime repointing before winter.",
)


class WhitespaceTokenizer:
    name = "stub-whitespace-v1"

    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: Sequence[str]) -> str:
        return " ".join(tokens)


def build_synthetic_corpus_tokens(target_tokens: int, seed: str) -> list[str]:
    rng = CounterRng(f"corpus:{seed}")
    tokens: list[str] = []
    para_idx = 0
    while len(tokens) < target_tokens:
        base = SYNTHETIC_PARAGRAPHS[rng.randint(0, len(SYNTHETIC_PARAGRAPHS) - 1)]
        sentence = f"[Doc{para_idx:05d}] {base}"
        tokens.extend(sentence.split())
        para_idx += 1
    return tokens[:target_tokens]


def _make_unique_key(
    rng: CounterRng,
    prefixes: Sequence[str],
    suffixes: Sequence[str],
    used_keys: set[str],
    haystack_text: str,
) -> tuple[str, str, str, int]:
    for _ in range(1000):
        w1 = rng.choice(prefixes)
        w2 = rng.choice(suffixes)
        nn = rng.randint(10, 99)
        key = f"{w1}-{w2}-{nn}"
        if key not in used_keys and key not in haystack_text:
            used_keys.add(key)
            return key, w1, w2, nn
    raise RuntimeError("Failed to synthesize collision-free key")


def _make_near_miss_decoy(
    rng: CounterRng,
    w1: str,
    w2: str,
    nn: int,
    prefixes: Sequence[str],
    suffixes: Sequence[str],
    used_keys: set[str],
    haystack_text: str,
) -> str:
    component = rng.randint(0, 2)
    for _ in range(1000):
        dw1, dw2, dnn = w1, w2, nn
        if component == 0:
            dw1 = rng.choice([w for w in prefixes if w != w1])
        elif component == 1:
            dw2 = rng.choice([w for w in suffixes if w != w2])
        else:
            dnn = rng.choice([n for n in range(10, 99) if n != nn])
        decoy = f"{dw1}-{dw2}-{dnn}"
        if decoy not in used_keys and decoy not in haystack_text:
            used_keys.add(decoy)
            return decoy
    raise RuntimeError("Failed to synthesize collision-free near-miss decoy")


def _make_unique_code(rng: CounterRng, used_codes: set[str], haystack_text: str) -> str:
    for _ in range(1000):
        code = f"{rng.randint(1_000_000, 9_999_999)}"
        if code not in used_codes and code not in haystack_text:
            used_codes.add(code)
            return code
    raise RuntimeError("Failed to synthesize unique 7-digit code")


def generate_locked_fixtures(
    split: str,
    length: int,
    num_haystacks: int,
    calls_per_haystack: int,
    questions_per_call: int = 16,
    seed: str = "lock4m-v1",
    corpus_token_provider: Callable[[int, str], list[str]] | None = None,
    tokenizer_decode: Callable[[Sequence[str]], str] | None = None,
    include_ordinal_diagnostic: bool = True,
) -> dict[str, Any]:
    if split not in ("cal", "test"):
        raise ValueError(f"split must be 'cal' or 'test', got {split}")
    if questions_per_call != 16:
        raise ValueError("LOCK-4M requires exactly 16 questions per call (12 MK-NIAH + 4 VT2)")

    prefixes = CAL_PREFIX_WORDS if split == "cal" else TEST_PREFIX_WORDS
    suffixes = CAL_SUFFIX_WORDS if split == "cal" else TEST_SUFFIX_WORDS
    token_provider = corpus_token_provider or build_synthetic_corpus_tokens
    decode_fn = tokenizer_decode or (lambda toks: " ".join(toks))

    haystacks_out: list[dict[str, Any]] = []
    calls_out: list[dict[str, Any]] = []
    rng = CounterRng(f"{seed}:{split}:{length}")

    for h_idx in range(num_haystacks):
        haystack_id = f"{split}-L{length}-H{h_idx:02d}"
        reserve_tokens = max(256, calls_per_haystack * 380)
        body_len = max(256, length - reserve_tokens)
        base_tokens = list(token_provider(body_len, f"{seed}:{haystack_id}"))
        sample_check_text = " ".join(str(t) for t in base_tokens[: min(len(base_tokens), 4000)])

        used_keys: set[str] = set()
        used_codes: set[str] = set()
        insertions: list[tuple[int, list[str]]] = []
        haystack_calls: list[dict[str, Any]] = []

        for c_idx in range(calls_per_haystack):
            call_id = f"{haystack_id}-C{c_idx:02d}"
            depth_bins = rng.shuffle(list(range(16)))
            call_questions: list[dict[str, Any]] = []

            for q_local_idx in range(12):
                bin_id = depth_bins[q_local_idx]
                pos = int(((bin_id + 0.5) / 16.0) * body_len)
                key, w1, w2, nn = _make_unique_key(rng, prefixes, suffixes, used_keys, sample_check_text)
                code = _make_unique_code(rng, used_codes, sample_check_text)
                decoy_key = _make_near_miss_decoy(rng, w1, w2, nn, prefixes, suffixes, used_keys, sample_check_text)
                decoy_code = _make_unique_code(rng, used_codes, sample_check_text)
                decoy_pos = (pos + max(16, body_len // 17)) % body_len

                target_line = f"Record: the access code for {key} is {code}."
                decoy_line = f"Record: the access code for {decoy_key} is {decoy_code}."
                insertions.append((pos, target_line.split()))
                insertions.append((decoy_pos, decoy_line.split()))

                call_questions.append(
                    {
                        "q_index": q_local_idx + 1,
                        "task": "mk_niah",
                        "depth_bin": bin_id,
                        "key": key,
                        "decoy_key": decoy_key,
                        "expected": code,
                        "decoy_code": decoy_code,
                        "position": pos,
                        "prompt_line": f"Q{q_local_idx + 1}: What is the 7-digit access code for {key}?",
                    }
                )

            for vt_idx in range(4):
                q_num = 13 + vt_idx
                bin_id = depth_bins[12 + vt_idx]
                pos_first = int(((bin_id + 0.5) / 16.0) * body_len)
                min_gap = max(32, int(0.25 * body_len))
                if pos_first + min_gap < body_len - 8:
                    pos_second = pos_first + min_gap + (rng.next_u64() % max(1, body_len - 8 - (pos_first + min_gap)))
                else:
                    pos_second = max(4, pos_first - min_gap - (rng.next_u64() % max(1, pos_first - min_gap - 4)))

                var_a, w1a, w2a, nna = _make_unique_key(rng, prefixes, suffixes, used_keys, sample_check_text)
                var_b, _, _, _ = _make_unique_key(rng, prefixes, suffixes, used_keys, sample_check_text)
                decoy_a = _make_near_miss_decoy(rng, w1a, w2a, nna, prefixes, suffixes, used_keys, sample_check_text)
                code = _make_unique_code(rng, used_codes, sample_check_text)
                decoy_code = _make_unique_code(rng, used_codes, sample_check_text)

                line_a = f"Record: the value of {var_a} is {code}."
                line_b = f"Record: the value of {var_b} equals the value of {var_a}."
                line_decoy = f"Record: the value of {decoy_a} is {decoy_code}."

                b_before_a = (rng.next_u64() % 2) == 0
                pos_a, pos_b = (pos_second, pos_first) if b_before_a else (pos_first, pos_second)
                pos_decoy = (pos_a + max(16, body_len // 19)) % body_len

                insertions.append((pos_a, line_a.split()))
                insertions.append((pos_b, line_b.split()))
                insertions.append((pos_decoy, line_decoy.split()))

                call_questions.append(
                    {
                        "q_index": q_num,
                        "task": "vt2",
                        "depth_bin": bin_id,
                        "key": var_b,
                        "anchor_key": var_a,
                        "decoy_key": decoy_a,
                        "expected": code,
                        "decoy_code": decoy_code,
                        "pos_a": pos_a,
                        "pos_b": pos_b,
                        "hop_separation": abs(pos_b - pos_a),
                        "hop_separation_fraction": round(abs(pos_b - pos_a) / float(body_len), 4),
                        "prompt_line": f"Q{q_num}: What is the 7-digit value of {var_b}?",
                    }
                )

            haystack_calls.append({"call_id": call_id, "questions": call_questions})

        insertions.sort(key=lambda pair: pair[0], reverse=True)
        assembled = list(base_tokens)
        for pos, line_tokens in insertions:
            clamped = max(0, min(len(assembled), pos))
            assembled[clamped:clamped] = line_tokens
        haystack_text = decode_fn(assembled)
        haystack_sha = sha256_text(haystack_text)

        haystacks_out.append(
            {
                "haystack_id": haystack_id,
                "split": split,
                "target_length": length,
                "token_count": len(assembled),
                "haystack_sha256": haystack_sha,
                "text": haystack_text,
            }
        )

        for call_entry in haystack_calls:
            q_lines = "\n".join(q["prompt_line"] for q in call_entry["questions"])
            question_suffix = (
                "\n\nAnswer each of the 16 questions below using ONLY the exact format "
                "'Q<k>: <7 digits>' on its own line, with no extra commentary.\n"
                f"{q_lines}\n"
            )
            full_prompt = haystack_text + question_suffix
            prompt_sha = sha256_text(full_prompt)

            ordinal_pair: dict[str, Any] | None = None
            if include_ordinal_diagnostic:
                mk_sorted = sorted(
                    [q for q in call_entry["questions"] if q["task"] == "mk_niah"],
                    key=lambda item: item["position"],
                )
                first_q, last_q = mk_sorted[0], mk_sorted[-1]
                ordinal_pair = {
                    "earlier_key": first_q["key"],
                    "later_key": last_q["key"],
                    "separation_tokens": last_q["position"] - first_q["position"],
                    "expected_earlier": first_q["key"],
                }

            calls_out.append(
                {
                    "fixture_id": call_entry["call_id"],
                    "haystack_id": haystack_id,
                    "split": split,
                    "length": length,
                    "prompt_sha256": prompt_sha,
                    "question_suffix": question_suffix,
                    "question_suffix_sha256": sha256_text(question_suffix),
                    "questions": call_entry["questions"],
                    "ordinal_diagnostic": ordinal_pair,
                }
            )

    manifest_body = {
        "schema": "lock4m.fixtures/v1",
        "seed": seed,
        "split": split,
        "length": length,
        "num_haystacks": num_haystacks,
        "calls_per_haystack": calls_per_haystack,
        "total_questions": len(calls_out) * questions_per_call,
        "haystacks": [
            {k: v for k, v in h.items() if k != "text"}
            for h in haystacks_out
        ],
        "calls": calls_out,
    }
    manifest_body["fixtures_sha256"] = sha256_json(manifest_body)
    return {"manifest": manifest_body, "haystacks_with_text": haystacks_out}


def build_g0_preflight_report(model_ids: Sequence[str] | None = None) -> dict[str, Any]:
    targets = list(model_ids) if model_ids else [GEMMA4_26B_A4B_SPEC.model_id, GEMMA4_E4B_SPEC.model_id]
    reports: dict[str, Any] = {}
    all_pass = True
    for mid in targets:
        spec = MODEL_SPECS[mid]
        rope_audit = audit_proportional_rope(
            head_dim=spec.global_head_dim,
            partial_rotary_factor=spec.partial_rotary_factor,
            rope_theta=spec.global_rope_theta,
        )
        lengths = (131072, 1048576, 2097152, 3932160) if spec.max_position_embeddings >= 262144 else (65536, 131072, 524288, 1048576)
        compute_proj = project_compute_and_memory(spec, lengths=lengths)
        all_pass = all_pass and bool(rope_audit["passes_horizon_thesis"])
        reports[mid] = {
            "spec": asdict(spec),
            "rope_audit": rope_audit,
            "compute_memory_projection": compute_proj,
        }
    return {
        "schema": "lock4m.preflight/v1",
        "gate_id": "G0",
        "pass": all_pass,
        "models": reports,
    }


def apply_horizon_torch(
    q: Any,
    positions: Any,
    alpha: float,
    l0: int,
    scope: str = "all_dims",
    partial_rotary_factor: float = 0.25,
) -> Any:
    import torch

    pos = positions.to(dtype=torch.float32)
    ratio = (pos + 1.0) / float(l0)
    active = ratio > 1.0
    if not bool(active.any().item()):
        return q
    scale = torch.where(active, 1.0 + alpha * torch.log(torch.clamp(ratio, min=1.0)), torch.ones_like(ratio))
    while scale.ndim < q.ndim:
        scale = scale.unsqueeze(-1)
    if scope == "all_dims":
        return torch.where(active.view(scale.shape), (q.float() * scale).to(q.dtype), q)
    if scope == "nope_only":
        head_dim = q.shape[-1]
        mask_np = neox_nope_dim_mask(head_dim=head_dim, partial_rotary_factor=partial_rotary_factor)
        mask = torch.as_tensor(mask_np, device=q.device, dtype=torch.bool)
        dim_scale = torch.where(mask, scale, torch.ones_like(scale))
        return torch.where(active.view(scale.shape), (q.float() * dim_scale).to(q.dtype), q)
    raise ValueError(f"Unsupported HORIZON scope: {scope}")
