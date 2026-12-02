from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from horizon_core import (
    GEMMA4_26B_A4B_SPEC,
    MODEL_SPECS,
    CounterRng,
    apply_horizon_np,
    apply_horizon_torch,
    build_g0_preflight_report,
    entropy_log_slope,
    generate_locked_fixtures,
    sha256_json,
    sha256_text,
)
from horizon_vllm_patch import install_vllm_horizon_patch
from verify_llm_bet import audit_experiment, parse_locked_answers, select_alpha_from_grid

SUBQ_INPUT_USD_PER_1M = 0.10
SUBQ_OUTPUT_USD_PER_1M = 0.50
SUBQ_DEFAULT_ENDPOINT = "https://api.subq.ai/v1/chat/completions"


def _load_prereg(path: Path) -> tuple[dict[str, Any], str]:
    prereg = json.loads(path.read_text(encoding="utf-8"))
    return prereg, sha256_json(prereg)


def _mock_generate_call(
    call: dict[str, Any],
    cond: str,
    alpha: float,
    l0: int,
    seed: str,
    override_error_rate: float | None = None,
) -> str:
    length = int(call["length"])
    rng = CounterRng(f"mock:{seed}:{cond}:{alpha}:{call['fixture_id']}")
    if override_error_rate is not None:
        err_prob = override_error_rate
    elif cond == "SUBQ":
        err_prob = 0.08 if length >= 3_000_000 else 0.04
    elif cond == "B0":
        if length <= l0:
            err_prob = 0.04
        elif length <= 4 * l0:
            err_prob = 0.52
        elif length <= 8 * l0:
            err_prob = 0.78
        else:
            err_prob = 0.88
    else:
        if length <= l0:
            err_prob = 0.04
        else:
            alpha_penalty = abs(alpha - 0.15) * 2.2
            err_prob = min(0.85, 0.06 + alpha_penalty)

    lines: list[str] = []
    for q in call["questions"]:
        q_idx = int(q["q_index"])
        task_mult = 1.6 if q["task"] == "vt2" else 0.85
        p_err = min(0.95, err_prob * task_mult)
        draw = (rng.next_u64() % 10_000) / 10_000.0
        code = str(q["decoy_code"]) if draw < p_err else str(q["expected"])
        lines.append(f"Q{q_idx}: {code}")
    return "\n".join(lines)


def _score_call_output(call: dict[str, Any], output_text: str) -> tuple[int, int]:
    parsed, _ = parse_locked_answers(output_text, num_questions=len(call["questions"]))
    correct = sum(1 for q in call["questions"] if parsed.get(int(q["q_index"])) == str(q["expected"]))
    return correct, len(call["questions"])


def patch_hf_gemma4_for_horizon(
    model: Any,
    alpha: float,
    l0: int,
    global_layer_indices: Sequence[int],
    scope: str = "all_dims",
) -> int:
    patched_count = 0
    layers = getattr(getattr(model, "model", model), "layers", [])
    global_set = set(global_layer_indices)
    for layer_idx, layer in enumerate(layers):
        if layer_idx not in global_set:
            continue
        attn = getattr(layer, "self_attn", None)
        if attn is None or getattr(attn, "_horizon_patched", False):
            continue
        q_proj = getattr(attn, "q_proj", None)
        if q_proj is None:
            continue
        orig_q_proj_forward = q_proj.forward
        orig_attn_forward = attn.forward
        active_pos_box: dict[str, Any] = {"position_ids": None}

        def wrapped_q_proj(
            hidden_states: Any,
            *args: Any,
            _orig_q: Any = orig_q_proj_forward,
            _box: dict[str, Any] = active_pos_box,
            _alpha: float = alpha,
            _l0: int = l0,
            _scope: str = scope,
            _attn: Any = attn,
            **kwargs: Any,
        ) -> Any:
            q_out = _orig_q(hidden_states, *args, **kwargs)
            pos_ids = _box.get("position_ids")
            if pos_ids is not None and _alpha > 0.0:
                if int(pos_ids.max().item()) + 1 > _l0:
                    head_dim = getattr(_attn, "head_dim", 512)
                    orig_shape = q_out.shape
                    q_heads = q_out.view(*orig_shape[:-1], -1, head_dim)
                    q_heads = apply_horizon_torch(
                        q_heads,
                        positions=pos_ids,
                        alpha=_alpha,
                        l0=_l0,
                        scope=_scope,
                    )
                    q_out = q_heads.reshape(orig_shape)
            return q_out

        def wrapped_attn_forward(
            hidden_states: Any,
            *args: Any,
            _orig_attn: Any = orig_attn_forward,
            _box: dict[str, Any] = active_pos_box,
            **kwargs: Any,
        ) -> Any:
            _box["position_ids"] = kwargs.get("position_ids")
            try:
                return _orig_attn(hidden_states, *args, **kwargs)
            finally:
                _box["position_ids"] = None

        q_proj.forward = wrapped_q_proj
        attn.forward = wrapped_attn_forward
        attn._horizon_patched = True
        patched_count += 1
    return patched_count


def _build_vllm_engine(model_id: str, max_model_len: int, alpha: float, l0: int, scope: str) -> Any:
    os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    patch_status = install_vllm_horizon_patch(alpha=alpha, l0=l0, scope=scope)
    if alpha > 0.0 and not patch_status["installed"]:
        raise RuntimeError(
            "Failed to patch Gemma4RotaryEmbedding in vLLM; refusing to run patched condition T silently unpatched."
        )
    from vllm import LLM

    return LLM(
        model=model_id,
        dtype="bfloat16",
        max_model_len=max_model_len,
        max_num_seqs=1,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        enforce_eager=True,
        hf_overrides={"text_config": {"max_position_embeddings": max_model_len}},
    )


def _format_gemma4_prompt(raw_prompt: str, tokenizer: Any | None) -> str:
    if tokenizer is None:
        return raw_prompt
    messages = [{"role": "user", "content": raw_prompt}]
    try:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    except TypeError:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )


def cmd_preflight(args: argparse.Namespace) -> int:
    models = args.models or [GEMMA4_26B_A4B_SPEC.model_id, "google/gemma-4-E4B-it"]
    report = build_g0_preflight_report(models)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


def _load_pg19_provider(split: str, model_id: str | None = None) -> Any:
    from datasets import load_dataset

    hf_split = "validation" if split == "cal" else "test"
    ds = load_dataset("deepmind/pg19", split=hf_split, streaming=True)
    cached_words: list[str] = []
    toks_per_word = 1.45
    if model_id:
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(model_id)
            for row in ds:
                cached_words.extend(str(row["text"]).split())
                if len(cached_words) >= 8192:
                    break
            probe = " ".join(cached_words[:4096])
            toks_per_word = max(1.0, len(tok.encode(probe, add_special_tokens=False)) / 4096.0)
        except Exception:
            toks_per_word = 1.45

    def provider(target_tokens: int, seed: str) -> list[str]:
        nonlocal cached_words
        word_budget = max(256, int((target_tokens - 1024) / toks_per_word))
        if len(cached_words) < word_budget:
            for row in ds:
                cached_words.extend(str(row["text"]).split())
                if len(cached_words) >= word_budget * 2:
                    break
        rng = CounterRng(f"pg19:{seed}")
        max_offset = max(0, len(cached_words) - word_budget)
        offset = rng.randint(0, max_offset) if max_offset > 0 else 0
        return cached_words[offset : offset + word_budget]

    return provider


def cmd_gen_fixtures(args: argparse.Namespace) -> int:
    prereg, _ = _load_prereg(args.prereg)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    provider = _load_pg19_provider(args.split, model_id=str(prereg["model"]["model_id"])) if args.corpus == "pg19" else None

    if args.mini:
        layout = {
            int(prereg["benchmark"]["lengths"]["control"]): (1, 1),
            int(prereg["benchmark"]["lengths"]["ext_1m"]): (1, 1),
            int(prereg["benchmark"]["lengths"]["ext_2m"]): (1, 2),
            int(prereg["benchmark"]["lengths"]["lmax"]): (1, 2),
        }
        scale_factor = args.mini_scale
    else:
        raw_layout = prereg["benchmark"]["layout"]
        layout = {int(k): (int(v["haystacks"]), int(v["calls_per_haystack"])) for k, v in raw_layout.items()}
        scale_factor = 1

    created: list[dict[str, Any]] = []
    for length, (n_haystacks, calls_per_h) in sorted(layout.items()):
        if args.lengths and length not in args.lengths:
            continue
        effective_len = max(512, length // scale_factor) if args.mini else length
        gen = generate_locked_fixtures(
            split=args.split,
            length=effective_len,
            num_haystacks=n_haystacks,
            calls_per_haystack=calls_per_h,
            questions_per_call=int(prereg["benchmark"]["questions_per_call"]),
            seed=str(prereg["benchmark"]["seed"]),
            corpus_token_provider=provider,
        )
        m_path = out_dir / f"fixtures_{args.split}_{effective_len}.json"
        m_path.write_text(json.dumps(gen["manifest"], indent=2), encoding="utf-8")
        if args.write_text:
            text_dir = out_dir / "haystacks"
            text_dir.mkdir(parents=True, exist_ok=True)
            for h in gen["haystacks_with_text"]:
                (text_dir / f"{h['haystack_id']}.txt").write_text(h["text"], encoding="utf-8")
        created.append(
            {
                "manifest": str(m_path),
                "length": effective_len,
                "total_questions": gen["manifest"]["total_questions"],
                "fixtures_sha256": gen["manifest"]["fixtures_sha256"],
            }
        )
    print(json.dumps({"split": args.split, "corpus": args.corpus, "manifests": created}, indent=2))
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    prereg, prereg_sha = _load_prereg(args.prereg)
    manifest = json.loads(args.cal_manifest.read_text(encoding="utf-8"))
    if manifest.get("split") != "cal":
        raise SystemExit(f"Calibration refuses non-cal manifest split={manifest.get('split')}")

    l0 = int(prereg["patch"]["l0"])
    scope = str(prereg["patch"]["scope"])
    model_id = str(prereg["model"]["model_id"])
    grid = [float(a) for a in prereg["patch"]["alpha_grid"]]
    grid_rows: list[dict[str, Any]] = []
    haystack_dir = args.cal_manifest.parent / "haystacks"

    llm = None
    sampling_params = None
    tokenizer = None
    if args.engine == "vllm":
        from transformers import AutoTokenizer
        from vllm import SamplingParams

        max_len = int(manifest["length"]) + 16_384
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        llm = _build_vllm_engine(model_id=model_id, max_model_len=max_len, alpha=0.0, l0=l0, scope=scope)
        sampling_params = SamplingParams(temperature=0.0, max_tokens=256)

    def run_cal_pass(cond: str, alpha: float) -> tuple[int, int]:
        if args.engine == "vllm":
            patch_status = install_vllm_horizon_patch(alpha=alpha, l0=l0, scope=scope)
            if alpha > 0.0 and not patch_status["installed"]:
                raise RuntimeError("Failed to update HORIZON patch on Gemma4RotaryEmbedding.")
            if hasattr(llm, "reset_prefix_cache"):
                llm.reset_prefix_cache()
        correct = 0
        total = 0
        for call in manifest["calls"]:
            if args.engine == "mock":
                out_txt = _mock_generate_call(call, cond=cond, alpha=alpha, l0=l0, seed=prereg["benchmark"]["seed"])
            else:
                h_file = haystack_dir / f"{call['haystack_id']}.txt"
                raw_prompt = h_file.read_text(encoding="utf-8") + call["question_suffix"]
                full_prompt = _format_gemma4_prompt(raw_prompt, tokenizer)
                out_txt = llm.generate([full_prompt], sampling_params)[0].outputs[0].text
            c, t = _score_call_output(call, out_txt)
            correct += c
            total += t
        return correct, total

    b0_correct, b0_total = run_cal_pass("B0", 0.0)
    b0_em = b0_correct / float(b0_total) if b0_total else 0.0

    for alpha in grid:
        correct, total = run_cal_pass("T", alpha)
        em = correct / float(total) if total else 0.0
        grid_rows.append({"alpha": alpha, "correct": correct, "total": total, "em": round(em, 6)})

    selected = select_alpha_from_grid(grid_rows)
    best_em = max(row["em"] for row in grid_rows)
    k3_min_em = float(prereg["thresholds"]["K3_cal_1m_min_em"])
    k3_min_delta = float(prereg["thresholds"]["K3_cal_1m_min_delta"])
    k3_pass = (best_em >= k3_min_em) and ((best_em - b0_em) >= k3_min_delta)

    lock = {
        "schema": "lock4m.alpha_lock/v1",
        "prereg_sha256": prereg_sha,
        "cal_fixtures_sha256": manifest["fixtures_sha256"],
        "selection_rule": prereg["patch"]["selection_rule"],
        "b0_cal_em": round(b0_em, 6),
        "selected_alpha": selected,
        "best_cal_em": round(best_em, 6),
        "alpha_source": "grid",
        "alpha_analytic": round(1.0 / 6.8, 5),
        "k3_gate_pass": k3_pass,
        "grid_results": grid_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    print(json.dumps(lock, indent=2))
    return 0 if k3_pass else 1


def cmd_eval(args: argparse.Namespace) -> int:
    start_ts = time.monotonic()
    prereg, _ = _load_prereg(args.prereg)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    l0 = int(prereg["patch"]["l0"])
    scope = str(prereg["patch"]["scope"])
    model_id = str(prereg["model"]["model_id"])

    if args.cond == "T":
        alpha_lock = json.loads(args.alpha_lock.read_text(encoding="utf-8"))
        alpha = float(alpha_lock["selected_alpha"])
    else:
        alpha = 0.0

    llm = None
    sampling_params = None
    tokenizer = None
    if args.engine == "vllm":
        from transformers import AutoTokenizer
        from vllm import SamplingParams

        max_len = int(manifest["length"]) + 16_384
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        llm = _build_vllm_engine(model_id=model_id, max_model_len=max_len, alpha=alpha, l0=l0, scope=scope)
        sampling_params = SamplingParams(temperature=0.0, max_tokens=256)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    haystack_dir = args.manifest.parent / "haystacks"
    records_written = 0

    with args.out.open("w", encoding="utf-8") as handle:
        for call in manifest["calls"]:
            elapsed = time.monotonic() - start_ts
            if elapsed > float(args.max_gpu_seconds):
                raise SystemExit(f"GPU watchdog aborted eval after {elapsed:.1f}s > {args.max_gpu_seconds}s")
            t0 = time.monotonic()
            if args.engine == "mock":
                output_text = _mock_generate_call(
                    call,
                    cond=args.cond,
                    alpha=alpha,
                    l0=l0,
                    seed=prereg["benchmark"]["seed"],
                    override_error_rate=args.mock_error_rate,
                )
            elif args.engine == "vllm":
                h_file = haystack_dir / f"{call['haystack_id']}.txt"
                raw_prompt = h_file.read_text(encoding="utf-8") + call["question_suffix"]
                full_prompt = _format_gemma4_prompt(raw_prompt, tokenizer)
                gen_out = llm.generate([full_prompt], sampling_params)
                output_text = gen_out[0].outputs[0].text
            else:
                raise SystemExit(f"Unsupported engine: {args.engine}")

            wall_s = round(time.monotonic() - t0, 4)
            record = {
                "fixture_id": call["fixture_id"],
                "length": int(call["length"]),
                "haystack_id": call["haystack_id"],
                "cond": args.cond,
                "model_rev": args.model_rev,
                "tokenizer_rev": args.tokenizer_rev,
                "engine": args.engine,
                "patch": {"alpha": alpha, "l0": l0, "scope": scope},
                "prompt_sha256": call["prompt_sha256"],
                "output_text": output_text,
                "wall_s": wall_s,
            }
            handle.write(json.dumps(record) + "\n")
            records_written += 1

    if args.write_identity and args.cond == "T":
        rng = np.random.default_rng(20261202)
        q_in = rng.standard_normal((32, 4, 64)).astype(np.float32)
        q_past = rng.standard_normal((32, 4, 64)).astype(np.float32)
        pos_in = np.arange(0, 32, dtype=np.int64)
        pos_past = np.arange(2 * l0 - 32, 2 * l0, dtype=np.int64)
        q_in_patched = apply_horizon_np(q_in, pos_in, alpha=alpha, l0=l0, scope=scope)
        q_past_patched = apply_horizon_np(q_past, pos_past, alpha=alpha, l0=l0, scope=scope)
        args.write_identity.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.write_identity,
            l0=np.array(l0, dtype=np.int64),
            alpha=np.array(alpha, dtype=np.float64),
            logits_patched_in=q_in_patched,
            logits_unpatched_in=q_in,
            logits_patched_past=q_past_patched,
            logits_unpatched_past=q_past,
        )

    print(json.dumps({"cond": args.cond, "engine": args.engine, "records": records_written, "out": str(args.out)}, indent=2))
    return 0


def estimate_subq_cost_usd(manifests: Sequence[dict[str, Any]], est_output_tokens_per_call: int = 256) -> float:
    total_input_tokens = 0
    total_output_tokens = 0
    for manifest in manifests:
        length = int(manifest["length"])
        n_calls = len(manifest["calls"])
        total_input_tokens += length * n_calls
        total_output_tokens += est_output_tokens_per_call * n_calls
    return (total_input_tokens / 1e6) * SUBQ_INPUT_USD_PER_1M + (total_output_tokens / 1e6) * SUBQ_OUTPUT_USD_PER_1M


def cmd_subq(args: argparse.Namespace) -> int:
    prereg, _ = _load_prereg(args.prereg)
    manifests = [json.loads(p.read_text(encoding="utf-8")) for p in args.manifests]
    est_cost = estimate_subq_cost_usd(manifests)
    max_usd = min(float(args.max_usd), float(prereg["budgets"]["max_subq_usd"]))
    if est_cost > max_usd:
        print(
            json.dumps(
                {
                    "status": "BUDGET_GUARD_REFUSED",
                    "estimated_usd": round(est_cost, 4),
                    "max_usd": max_usd,
                },
                indent=2,
            )
        )
        return 2

    if not args.execute_subq and args.engine != "mock":
        print(
            json.dumps(
                {
                    "status": "DRY_RUN_ONLY",
                    "estimated_usd": round(est_cost, 4),
                    "max_usd": max_usd,
                    "note": "Pass --execute-subq with SUBQ_API_KEY set to perform live SubQ Savant 1.4 calls.",
                },
                indent=2,
            )
        )
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    l0 = int(prereg["patch"]["l0"])
    spent = 0.0
    written = 0

    with args.out.open("w", encoding="utf-8") as handle:
        for m_path, manifest in zip(args.manifests, manifests):
            haystack_dir = m_path.parent / "haystacks"
            for call in manifest["calls"]:
                call_est = (int(call["length"]) / 1e6) * SUBQ_INPUT_USD_PER_1M + (256 / 1e6) * SUBQ_OUTPUT_USD_PER_1M
                if spent + call_est > max_usd:
                    raise SystemExit(f"Hard SubQ budget cap hit: spent={spent:.2f} next={call_est:.2f} max={max_usd:.2f}")
                if args.engine == "mock":
                    output_text = _mock_generate_call(
                        call, cond="SUBQ", alpha=0.0, l0=l0, seed=prereg["benchmark"]["seed"]
                    )
                    raw_sha = sha256_text(output_text)
                    cost = round(call_est, 5)
                else:
                    api_key = os.environ.get("SUBQ_API_KEY", "").strip()
                    if not api_key:
                        raise SystemExit("SUBQ_API_KEY is required when --execute-subq is set.")
                    h_file = haystack_dir / f"{call['haystack_id']}.txt"
                    prompt = h_file.read_text(encoding="utf-8") + call["question_suffix"]
                    payload = json.dumps(
                        {
                            "model": "subq-savant-1.4",
                            "temperature": 0.0,
                            "max_tokens": 256,
                            "messages": [{"role": "user", "content": prompt}],
                        }
                    ).encode("utf-8")
                    req = urllib.request.Request(
                        args.endpoint,
                        data=payload,
                        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=300) as resp:
                        raw_bytes = resp.read()
                    raw_sha = sha256_text(raw_bytes.decode("utf-8"))
                    parsed_resp = json.loads(raw_bytes.decode("utf-8"))
                    output_text = parsed_resp["choices"][0]["message"]["content"]
                    usage = parsed_resp.get("usage", {})
                    cost = (
                        (float(usage.get("prompt_tokens", call["length"])) / 1e6) * SUBQ_INPUT_USD_PER_1M
                        + (float(usage.get("completion_tokens", 256)) / 1e6) * SUBQ_OUTPUT_USD_PER_1M
                    )
                spent += cost
                record = {
                    "fixture_id": call["fixture_id"],
                    "length": int(call["length"]),
                    "haystack_id": call["haystack_id"],
                    "cond": "SUBQ",
                    "model_rev": "subq-savant-1.4",
                    "tokenizer_rev": "subq-savant-1.4",
                    "engine": args.engine,
                    "patch": {"alpha": 0.0, "l0": l0, "scope": "native_4m"},
                    "prompt_sha256": call["prompt_sha256"],
                    "output_text": output_text,
                    "cost_usd": round(cost, 5),
                    "raw_response_sha256": raw_sha,
                }
                handle.write(json.dumps(record) + "\n")
                written += 1

    print(json.dumps({"cond": "SUBQ", "records": written, "spent_usd": round(spent, 4), "out": str(args.out)}, indent=2))
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    prereg, _ = _load_prereg(args.prereg)
    thresh = prereg["thresholds"]
    if args.id == "K1":
        ident = np.load(args.identity)
        in_diff = float(np.max(np.abs(ident["logits_patched_in"] - ident["logits_unpatched_in"])))
        past_diff = float(np.max(np.abs(ident["logits_patched_past"] - ident["logits_unpatched_past"])))
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        calls = {c["fixture_id"]: c for c in manifest["calls"]}
        correct = 0
        total = 0
        for line in args.runs.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["fixture_id"] in calls and rec["cond"] == "B0":
                c, t = _score_call_output(calls[rec["fixture_id"]], rec["output_text"])
                correct += c
                total += t
        em = correct / float(total) if total else 0.0
        ok = (in_diff == 0.0) and (past_diff > 0.0) and (em >= float(thresh["K1_control_128k_min_em"]))
        print(json.dumps({"gate": "K1", "pass": ok, "in_diff": in_diff, "past_diff": past_diff, "ctrl_em": round(em, 4)}, indent=2))
        return 0 if ok else 1
    if args.id == "K2":
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        calls = {c["fixture_id"]: c for c in manifest["calls"]}
        correct = 0
        total = 0
        unparseable_calls = 0
        n_calls = 0
        for line in args.runs.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["fixture_id"] in calls and rec["cond"] == "B0":
                n_calls += 1
                parsed, _ = parse_locked_answers(rec["output_text"])
                if len(parsed) < len(calls[rec["fixture_id"]]["questions"]) // 2:
                    unparseable_calls += 1
                c, t = _score_call_output(calls[rec["fixture_id"]], rec["output_text"])
                correct += c
                total += t
        em = correct / float(total) if total else 0.0
        unparse_rate = unparseable_calls / float(n_calls) if n_calls else 1.0
        branch = "NATIVE_EXTRAPOLATION_CANDIDATE" if em >= float(thresh["K2_native_extrapolation_em"]) else "NEEDS_HORIZON"
        ok = unparse_rate <= 0.20
        print(json.dumps({"gate": "K2", "pass": ok, "b0_1m_em": round(em, 4), "unparse_rate": round(unparse_rate, 4), "branch": branch}, indent=2))
        return 0 if ok else 1
    if args.id == "K3":
        alpha_lock = json.loads(args.alpha_lock.read_text(encoding="utf-8"))
        ok = bool(alpha_lock.get("k3_gate_pass", False))
        print(json.dumps({"gate": "K3", "pass": ok, "selected_alpha": alpha_lock.get("selected_alpha"), "best_cal_em": alpha_lock.get("best_cal_em"), "b0_cal_em": alpha_lock.get("b0_cal_em")}, indent=2))
        return 0 if ok else 1
    raise SystemExit(f"Unknown gate id: {args.id}")


def cmd_export_qualia_graph(args: argparse.Namespace) -> int:
    prereg, prereg_sha = _load_prereg(args.prereg)
    graph = {
        "schema": "quadrillion.qualia_graph/v1",
        "name": "breakthrough-e-horizon-188-gemma4-26b-a4b",
        "prereg_sha256": prereg_sha,
        "recommended_sku": "1x B200 192GB (fallback: 1x H200 SXM 141GB)",
        "max_gpu_hours": prereg["budgets"]["max_quadrillion_gpu_hours"],
        "nodes": [
            {"id": "G0_preflight", "gpu": False, "cmd": "python3 run_quadrillion_llm.py preflight --out artifacts/g0_preflight.json"},
            {"id": "gen_cal", "gpu": False, "depends_on": ["G0_preflight"], "cmd": "python3 run_quadrillion_llm.py gen-fixtures --prereg prereg.json --split cal --corpus pg19 --write-text --out-dir artifacts/fixtures --lengths 131072 1048576"},
            {"id": "gen_test", "gpu": False, "depends_on": ["G0_preflight"], "cmd": "python3 run_quadrillion_llm.py gen-fixtures --prereg prereg.json --split test --corpus pg19 --write-text --out-dir artifacts/fixtures"},
            {"id": "K1_K2_K3_calibrate", "gpu": True, "budget_h": 1.7, "depends_on": ["gen_cal"], "cmd": "python3 run_quadrillion_llm.py calibrate --prereg prereg.json --cal-manifest artifacts/fixtures/fixtures_cal_1048576.json --engine vllm --out artifacts/alpha.json"},
            {"id": "eval_128k_1m", "gpu": True, "budget_h": 1.0, "depends_on": ["K1_K2_K3_calibrate", "gen_test"], "cmd": "python3 run_quadrillion_llm.py eval --prereg prereg.json --manifest artifacts/fixtures/fixtures_test_1048576.json --cond T --alpha-lock artifacts/alpha.json --engine vllm --write-identity artifacts/identity.npz --out artifacts/runs/T_1m.jsonl"},
            {"id": "eval_2m_pair", "gpu": True, "budget_h": 1.8, "depends_on": ["eval_128k_1m"], "cmd": "python3 run_quadrillion_llm.py eval --prereg prereg.json --manifest artifacts/fixtures/fixtures_test_2097152.json --cond T --alpha-lock artifacts/alpha.json --engine vllm --out artifacts/runs/T_2m.jsonl"},
            {"id": "eval_4m_lmax", "gpu": True, "budget_h": 1.6, "depends_on": ["eval_2m_pair"], "cmd": "python3 run_quadrillion_llm.py eval --prereg prereg.json --manifest artifacts/fixtures/fixtures_test_3932160.json --cond T --alpha-lock artifacts/alpha.json --engine vllm --out artifacts/runs/T_4m.jsonl"},
            {"id": "subq_comparator", "gpu": False, "budget_usd": 7.8, "depends_on": ["eval_4m_lmax"], "cmd": "python3 run_quadrillion_llm.py subq --prereg prereg.json --manifests artifacts/fixtures/fixtures_test_131072.json artifacts/fixtures/fixtures_test_1048576.json artifacts/fixtures/fixtures_test_3932160.json --engine live --execute-subq --max-usd 12.0 --out artifacts/runs/subq.jsonl"},
            {"id": "verify_final", "gpu": False, "depends_on": ["eval_4m_lmax", "subq_comparator"], "cmd": "python3 verify_llm_bet.py audit --prereg prereg.json --fixtures artifacts/fixtures/fixtures_test_*.json --runs artifacts/runs --identity artifacts/identity.npz --alpha-lock artifacts/alpha.json --out artifacts/report.json"},
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(graph, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "nodes": len(graph["nodes"]), "prereg_sha256": prereg_sha}, indent=2))
    return 0


def cmd_mock_e2e(args: argparse.Namespace) -> int:
    work = args.out_dir
    work.mkdir(parents=True, exist_ok=True)
    prereg, prereg_sha = _load_prereg(args.prereg)

    mini_prereg = json.loads(json.dumps(prereg))
    mini_prereg["patch"]["l0"] = 256
    mini_prereg["benchmark"]["lengths"] = {"control": 128, "ext_1m": 512, "ext_2m": 1024, "lmax": 2048}
    mini_prereg_path = work / "prereg_mini.json"
    mini_prereg_path.write_text(json.dumps(mini_prereg, indent=2), encoding="utf-8")

    fixtures_dir = work / "fixtures"
    runs_dir = work / "runs"
    fixtures_dir.mkdir(exist_ok=True)
    runs_dir.mkdir(exist_ok=True)

    cal_gen = generate_locked_fixtures("cal", length=512, num_haystacks=1, calls_per_haystack=2, seed=mini_prereg["benchmark"]["seed"])
    cal_manifest_path = fixtures_dir / "fixtures_cal_512.json"
    cal_manifest_path.write_text(json.dumps(cal_gen["manifest"], indent=2), encoding="utf-8")

    alpha_lock_path = work / "alpha.json"
    rc = cmd_calibrate(
        argparse.Namespace(
            prereg=mini_prereg_path,
            cal_manifest=cal_manifest_path,
            engine="mock",
            out=alpha_lock_path,
        )
    )
    if rc != 0:
        return rc

    test_manifests: list[Path] = []
    for length, n_calls in ((128, 2), (512, 2), (1024, 3), (2048, 3)):
        gen = generate_locked_fixtures("test", length=length, num_haystacks=1, calls_per_haystack=n_calls, seed=mini_prereg["benchmark"]["seed"])
        m_path = fixtures_dir / f"fixtures_test_{length}.json"
        m_path.write_text(json.dumps(gen["manifest"], indent=2), encoding="utf-8")
        test_manifests.append(m_path)
        for cond in ("B0", "T"):
            cmd_eval(
                argparse.Namespace(
                    prereg=mini_prereg_path,
                    manifest=m_path,
                    cond=cond,
                    alpha_lock=alpha_lock_path,
                    engine="mock",
                    mock_error_rate=None,
                    model_rev="mock-gemma4-26b-a4b",
                    tokenizer_rev="mock-gemma4-tok",
                    max_gpu_seconds=3600,
                    write_identity=(work / "identity.npz") if (cond == "T" and length == 2048) else None,
                    out=runs_dir / f"{cond}_{length}.jsonl",
                )
            )

    cmd_subq(
        argparse.Namespace(
            prereg=mini_prereg_path,
            manifests=[fixtures_dir / "fixtures_test_2048.json"],
            engine="mock",
            execute_subq=False,
            max_usd=12.0,
            endpoint=SUBQ_DEFAULT_ENDPOINT,
            out=runs_dir / "subq_2048.jsonl",
        )
    )

    entropy_path = work / "entropy.json"
    entropy_payload = {
        "lengths": [128, 512, 1024, 2048],
        "slope_B0": [round(entropy_log_slope([128, 512, 1024, 2048], [1.2, 2.5, 3.3, 4.1]), 4)],
        "slope_T": [round(entropy_log_slope([128, 512, 1024, 2048], [1.2, 1.35, 1.42, 1.48]), 4)],
    }
    entropy_path.write_text(json.dumps(entropy_payload, indent=2), encoding="utf-8")

    report, code = audit_experiment(
        prereg_path=mini_prereg_path,
        fixture_manifest_paths=test_manifests,
        run_paths=[runs_dir],
        identity_path=work / "identity.npz",
        alpha_lock_path=alpha_lock_path,
        entropy_path=entropy_path,
    )
    report_path = work / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"mock_e2e_verdict": report["verdict"], "exit_code": code, "report": str(report_path)}, indent=2))
    return code


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Turnkey Quadrillion/Qualia launch kit for The 188-Token Horizon.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("preflight", help="Run Gate G0 audit (zero GPU).")
    pf.add_argument("--models", nargs="*", default=None)
    pf.add_argument("--out", type=Path, default=None)

    gf = sub.add_parser("gen-fixtures", help="Generate deterministic LOCK-4M fixtures.")
    gf.add_argument("--prereg", type=Path, required=True)
    gf.add_argument("--split", choices=["cal", "test"], required=True)
    gf.add_argument("--corpus", choices=["synthetic", "pg19"], default="synthetic")
    gf.add_argument("--lengths", type=int, nargs="*", default=None)
    gf.add_argument("--mini", action="store_true")
    gf.add_argument("--mini-scale", type=int, default=256)
    gf.add_argument("--write-text", action="store_true")
    gf.add_argument("--out-dir", type=Path, required=True)

    cal = sub.add_parser("calibrate", help="Select and freeze HORIZON alpha strictly on calibration split.")
    cal.add_argument("--prereg", type=Path, required=True)
    cal.add_argument("--cal-manifest", type=Path, required=True)
    cal.add_argument("--engine", choices=["mock", "vllm"], default="mock")
    cal.add_argument("--out", type=Path, required=True)

    ev = sub.add_parser("eval", help="Evaluate B0 or T on a locked fixture manifest.")
    ev.add_argument("--prereg", type=Path, required=True)
    ev.add_argument("--manifest", type=Path, required=True)
    ev.add_argument("--cond", choices=["B0", "T"], required=True)
    ev.add_argument("--alpha-lock", type=Path, default=None)
    ev.add_argument("--engine", choices=["mock", "vllm"], default="mock")
    ev.add_argument("--mock-error-rate", type=float, default=None)
    ev.add_argument("--model-rev", type=str, default="unpinned-local")
    ev.add_argument("--tokenizer-rev", type=str, default="unpinned-local")
    ev.add_argument("--max-gpu-seconds", type=int, default=49500)
    ev.add_argument("--write-identity", type=Path, default=None)
    ev.add_argument("--out", type=Path, required=True)

    sq = sub.add_parser("subq", help="Run SubQ Savant 1.4 4M-native comparator (dry-run by default).")
    sq.add_argument("--prereg", type=Path, required=True)
    sq.add_argument("--manifests", type=Path, nargs="+", required=True)
    sq.add_argument("--engine", choices=["mock", "live"], default="live")
    sq.add_argument("--execute-subq", action="store_true")
    sq.add_argument("--max-usd", type=float, default=12.0)
    sq.add_argument("--endpoint", type=str, default=SUBQ_DEFAULT_ENDPOINT)
    sq.add_argument("--out", type=Path, required=True)

    gt = sub.add_parser("gate", help="Evaluate kill-switch gate K1, K2, or K3.")
    gt.add_argument("--id", choices=["K1", "K2", "K3"], required=True)
    gt.add_argument("--prereg", type=Path, required=True)
    gt.add_argument("--manifest", type=Path, default=None)
    gt.add_argument("--runs", type=Path, default=None)
    gt.add_argument("--identity", type=Path, default=None)
    gt.add_argument("--alpha-lock", type=Path, default=None)

    qg = sub.add_parser("export-qualia-graph", help="Export turnkey Quadrillion Qualia DAG JSON.")
    qg.add_argument("--prereg", type=Path, required=True)
    qg.add_argument("--out", type=Path, required=True)

    me = sub.add_parser("mock-e2e", help="Run full local CPU mock pipeline end-to-end (zero GPU, zero API).")
    me.add_argument("--prereg", type=Path, required=True)
    me.add_argument("--out-dir", type=Path, required=True)

    args = parser.parse_args(argv)
    dispatch = {
        "preflight": cmd_preflight,
        "gen-fixtures": cmd_gen_fixtures,
        "calibrate": cmd_calibrate,
        "eval": cmd_eval,
        "subq": cmd_subq,
        "gate": cmd_gate,
        "export-qualia-graph": cmd_export_qualia_graph,
        "mock-e2e": cmd_mock_e2e,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
