from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from horizon_core import (
    apply_horizon_np,
    audit_proportional_rope,
    build_g0_preflight_report,
    generate_locked_fixtures,
    sha256_file,
    sha256_json,
)

ANSWER_LINE_RE = re.compile(r"^Q(\d+):\s*(\d{7})\s*$")
Z_95 = 1.959963984540054


def parse_locked_answers(output_text: str, num_questions: int = 16) -> tuple[dict[int, str], int]:
    answers: dict[int, str] = {}
    unparseable_lines = 0
    for raw_line in output_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = ANSWER_LINE_RE.match(line)
        if not match:
            unparseable_lines += 1
            continue
        q_idx = int(match.group(1))
        code = match.group(2)
        if 1 <= q_idx <= num_questions and q_idx not in answers:
            answers[q_idx] = code
    return answers, unparseable_lines


def wilson_ci_95(correct: int, total: int) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    p = correct / float(total)
    z2 = Z_95 * Z_95
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (Z_95 * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def mcnemar_exact_p(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    try:
        from scipy.stats import binomtest

        return float(binomtest(k, n, 0.5, alternative="two-sided").pvalue)
    except Exception:
        tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
        return float(min(1.0, 2.0 * tail))


def select_alpha_from_grid(grid_results: Sequence[dict[str, Any]]) -> float:
    if not grid_results:
        raise ValueError("Empty calibration grid results")
    best = sorted(
        grid_results,
        key=lambda row: (-float(row["em"]), float(row["alpha"])),
    )[0]
    return float(best["alpha"])


def _verify_manifest_integrity(manifest_path: Path) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    recorded_sha = data.get("fixtures_sha256")
    body = {k: v for k, v in data.items() if k != "fixtures_sha256"}
    computed_sha = sha256_json(body)
    if recorded_sha != computed_sha:
        errors.append(
            f"Fixture manifest SHA mismatch in {manifest_path.name}: recorded={recorded_sha} computed={computed_sha}"
        )
    return data, errors


def _load_run_records(run_paths: Sequence[Path]) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[str]]:
    records: list[dict[str, Any]] = []
    file_hashes: list[dict[str, str]] = []
    errors: list[str] = []
    resolved: list[Path] = []
    for p in run_paths:
        if p.is_dir():
            resolved.extend(sorted(p.glob("*.jsonl")))
        elif p.is_file():
            resolved.append(p)
        else:
            errors.append(f"Run path does not exist: {p}")
    for file_path in resolved:
        file_hashes.append({"file": file_path.name, "sha256": sha256_file(file_path)})
        for line_no, raw in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"Invalid JSON in {file_path.name}:{line_no}: {exc}")
                continue
            records.append(rec)
    return records, file_hashes, errors


def audit_experiment(
    prereg_path: Path,
    fixture_manifest_paths: Sequence[Path],
    run_paths: Sequence[Path],
    identity_path: Path,
    alpha_lock_path: Path,
    expected_prereg_sha: str | None = None,
    entropy_path: Path | None = None,
) -> tuple[dict[str, Any], int]:
    integrity_errors: list[str] = []

    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    prereg_sha = sha256_json(prereg)
    if expected_prereg_sha and prereg_sha != expected_prereg_sha:
        integrity_errors.append(
            f"Prereg SHA mismatch: expected={expected_prereg_sha} actual={prereg_sha}"
        )

    alpha_lock = json.loads(alpha_lock_path.read_text(encoding="utf-8"))
    if alpha_lock.get("prereg_sha256") != prereg_sha:
        integrity_errors.append(
            f"alpha_lock prereg_sha256 mismatch: lock={alpha_lock.get('prereg_sha256')} actual={prereg_sha}"
        )
    selected_alpha = float(alpha_lock["selected_alpha"])
    allowed_grid = [float(a) for a in prereg["patch"]["alpha_grid"]]
    if not any(abs(selected_alpha - g) < 1e-12 for g in allowed_grid):
        integrity_errors.append(f"selected_alpha={selected_alpha} not in prereg alpha_grid={allowed_grid}")
    grid_results = alpha_lock.get("grid_results", [])
    if grid_results:
        recomputed_alpha = select_alpha_from_grid(grid_results)
        if abs(recomputed_alpha - selected_alpha) > 1e-12:
            integrity_errors.append(
                f"selected_alpha={selected_alpha} violates pre-registered rule (recomputed={recomputed_alpha})"
            )

    manifests: list[dict[str, Any]] = []
    call_index: dict[str, dict[str, Any]] = {}
    fixtures_by_length: dict[int, set[str]] = {}
    for m_path in sorted(fixture_manifest_paths):
        manifest, m_errs = _verify_manifest_integrity(m_path)
        integrity_errors.extend(m_errs)
        manifests.append(manifest)
        for call in manifest.get("calls", []):
            fid = call["fixture_id"]
            if fid in call_index:
                integrity_errors.append(f"Duplicate fixture_id across manifests: {fid}")
            call_index[fid] = call
            fixtures_by_length.setdefault(int(call["length"]), set()).add(fid)

    fixtures_combined_sha = sha256_json(
        [{"split": m.get("split"), "length": m.get("length"), "sha": m.get("fixtures_sha256")} for m in manifests]
    )

    records, run_file_hashes, load_errs = _load_run_records(run_paths)
    integrity_errors.extend(load_errs)

    required_fields = {"fixture_id", "length", "haystack_id", "cond", "prompt_sha256", "output_text", "patch"}
    seen_pairs: set[tuple[str, str]] = set()
    model_revs: set[str] = set()
    tok_revs: set[str] = set()
    fixture_mismatch_count = 0
    unparseable_total = 0

    item_outcomes: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    per_question_scores: dict[tuple[str, int, str, int], int] = {}
    covered_by_cond_len: dict[tuple[str, int], set[str]] = {}
    subq_cost_usd = 0.0
    subq_raw_shas: list[str] = []

    l0 = int(prereg["patch"]["l0"])
    expected_scope = str(prereg["patch"]["scope"])
    q_per_call = int(prereg["benchmark"]["questions_per_call"])

    for rec in records:
        missing = required_fields - set(rec.keys())
        if missing:
            integrity_errors.append(f"Run record missing required fields {sorted(missing)}")
            continue
        cond = str(rec["cond"])
        fid = str(rec["fixture_id"])
        length = int(rec["length"])
        pair_key = (cond, fid)
        if pair_key in seen_pairs:
            integrity_errors.append(f"Duplicate run record for cond={cond} fixture_id={fid}")
            continue
        seen_pairs.add(pair_key)

        if fid not in call_index:
            integrity_errors.append(f"Unexpected fixture_id not in locked manifests: {fid}")
            fixture_mismatch_count += 1
            continue
        fixture = call_index[fid]
        if int(fixture["length"]) != length:
            integrity_errors.append(
                f"Length mismatch for {fid}: record={length} fixture={fixture['length']}"
            )
            fixture_mismatch_count += 1
            continue
        if rec["prompt_sha256"] != fixture["prompt_sha256"]:
            integrity_errors.append(
                f"Prompt SHA mismatch for {fid} ({cond}): record={rec['prompt_sha256']} fixture={fixture['prompt_sha256']}"
            )
            fixture_mismatch_count += 1
            continue

        patch = rec.get("patch") or {}
        if cond == "T":
            if abs(float(patch.get("alpha", -1.0)) - selected_alpha) > 1e-12:
                integrity_errors.append(
                    f"Patch alpha mismatch for {fid}: record={patch.get('alpha')} lock={selected_alpha}"
                )
            if int(patch.get("l0", -1)) != l0 or str(patch.get("scope", "")) != expected_scope:
                integrity_errors.append(f"Patch l0/scope mismatch for {fid}: {patch}")
            model_revs.add(str(rec.get("model_rev", "")))
            tok_revs.add(str(rec.get("tokenizer_rev", "")))
        elif cond == "B0":
            if abs(float(patch.get("alpha", -1.0))) > 1e-12:
                integrity_errors.append(f"Unpatched baseline B0 has non-zero alpha for {fid}: {patch}")
            model_revs.add(str(rec.get("model_rev", "")))
            tok_revs.add(str(rec.get("tokenizer_rev", "")))
        elif cond == "SUBQ":
            subq_cost_usd += float(rec.get("cost_usd", 0.0))
            if rec.get("raw_response_sha256"):
                subq_raw_shas.append(str(rec["raw_response_sha256"]))
        else:
            integrity_errors.append(f"Unknown condition label: {cond}")
            continue

        covered_by_cond_len.setdefault((cond, length), set()).add(fid)
        parsed, unparseable = parse_locked_answers(str(rec["output_text"]), num_questions=q_per_call)
        unparseable_total += unparseable

        for q in fixture["questions"]:
            q_idx = int(q["q_index"])
            task = str(q["task"])
            expected_ans = str(q["expected"])
            got = parsed.get(q_idx)
            correct = 1 if got == expected_ans else 0
            item_outcomes.setdefault((cond, length, task), []).append(
                {"fixture_id": fid, "q_index": q_idx, "correct": correct}
            )
            item_outcomes.setdefault((cond, length, "overall"), []).append(
                {"fixture_id": fid, "q_index": q_idx, "correct": correct}
            )
            per_question_scores[(cond, length, fid, q_idx)] = correct

    if len(model_revs) > 1:
        integrity_errors.append(f"Inconsistent model_rev across runs: {sorted(model_revs)}")
    if len(tok_revs) > 1:
        integrity_errors.append(f"Inconsistent tokenizer_rev across runs: {sorted(tok_revs)}")

    for (cond, length), seen_fids in covered_by_cond_len.items():
        expected_fids = fixtures_by_length.get(length, set())
        missing_fids = sorted(expected_fids - seen_fids)
        if missing_fids:
            integrity_errors.append(
                f"Incomplete coverage for cond={cond} length={length}: missing {len(missing_fids)} fixture(s), first={missing_fids[0]}"
            )

    if not identity_path.is_file():
        integrity_errors.append(f"Missing identity check artifact: {identity_path}")
        identity_info = {
            "max_abs_diff_in_window": float("nan"),
            "max_abs_diff_past_l0": float("nan"),
            "active_past_l0": False,
        }
    else:
        ident = np.load(identity_path)
        ident_l0 = int(ident["l0"].item())
        ident_alpha = float(ident["alpha"].item())
        in_diff = float(np.max(np.abs(ident["logits_patched_in"] - ident["logits_unpatched_in"])))
        past_diff = float(np.max(np.abs(ident["logits_patched_past"] - ident["logits_unpatched_past"])))
        if ident_l0 != l0:
            integrity_errors.append(f"identity.npz l0 mismatch: {ident_l0} != {l0}")
        if abs(ident_alpha - selected_alpha) > 1e-12:
            integrity_errors.append(f"identity.npz alpha mismatch: {ident_alpha} != {selected_alpha}")
        identity_info = {
            "max_abs_diff_in_window": in_diff,
            "max_abs_diff_past_l0": past_diff,
            "active_past_l0": bool(past_diff > 0.0),
        }

    if integrity_errors:
        report = {
            "schema": "lock4m.report/v1",
            "prereg_sha256": prereg_sha,
            "fixtures_sha256": fixtures_combined_sha,
            "verifier_sha256": sha256_file(Path(__file__)),
            "verdict": "INTEGRITY_FAIL",
            "integrity": {
                "pass": False,
                "errors": integrity_errors,
                "run_files": run_file_hashes,
                "unparseable": unparseable_total,
                "fixture_mismatch": fixture_mismatch_count,
            },
        }
        return report, 2

    results_rows: list[dict[str, Any]] = []
    score_lookup: dict[tuple[str, int, str], float] = {}
    for (cond, length, task), rows in sorted(item_outcomes.items()):
        n = len(rows)
        correct = sum(r["correct"] for r in rows)
        em = correct / float(n) if n > 0 else 0.0
        score_lookup[(cond, length, task)] = em
        results_rows.append(
            {
                "cond": cond,
                "length": length,
                "task": task,
                "n": n,
                "correct": correct,
                "em": round(em, 6),
                "wilson95": wilson_ci_95(correct, n),
            }
        )

    lengths_cfg = prereg["benchmark"]["lengths"]
    len_ctrl = int(lengths_cfg["control"])
    len_1m = int(lengths_cfg["ext_1m"])
    len_2m = int(lengths_cfg["ext_2m"])
    len_lmax = int(lengths_cfg["lmax"])

    paired_rows: list[dict[str, Any]] = []
    paired_lookup: dict[int, dict[str, Any]] = {}
    for eval_len in sorted({len_ctrl, len_1m, len_2m, len_lmax}):
        fids = sorted(fixtures_by_length.get(eval_len, set()))
        n10 = 0
        n01 = 0
        n11 = 0
        n00 = 0
        matched = 0
        for fid in fids:
            for q_idx in range(1, q_per_call + 1):
                k_b0 = ("B0", eval_len, fid, q_idx)
                k_t = ("T", eval_len, fid, q_idx)
                if k_b0 in per_question_scores and k_t in per_question_scores:
                    b0_ok = per_question_scores[k_b0]
                    t_ok = per_question_scores[k_t]
                    matched += 1
                    if t_ok == 1 and b0_ok == 0:
                        n10 += 1
                    elif t_ok == 0 and b0_ok == 1:
                        n01 += 1
                    elif t_ok == 1 and b0_ok == 1:
                        n11 += 1
                    else:
                        n00 += 1
        if matched > 0:
            row = {
                "length": eval_len,
                "n_paired": matched,
                "n11": n11,
                "n10": n10,
                "n01": n01,
                "n00": n00,
                "delta_em": round((n10 - n01) / float(matched), 6),
                "mcnemar_p": mcnemar_exact_p(n10, n01),
            }
            paired_rows.append(row)
            paired_lookup[eval_len] = row

    thresh = prereg["thresholds"]
    t_ctrl = score_lookup.get(("T", len_ctrl, "overall"), score_lookup.get(("B0", len_ctrl, "overall"), 0.0))
    t_lmax = score_lookup.get(("T", len_lmax, "overall"), 0.0)
    t_lmax_mk = score_lookup.get(("T", len_lmax, "mk_niah"), 0.0)
    t_lmax_vt2 = score_lookup.get(("T", len_lmax, "vt2"), 0.0)
    t_2m = score_lookup.get(("T", len_2m, "overall"), 0.0)

    b0_ctrl = score_lookup.get(("B0", len_ctrl, "overall"), 0.0)
    b0_2m = score_lookup.get(("B0", len_2m, "overall"), 0.0)
    b0_lmax = score_lookup.get(("B0", len_lmax, "overall"), 0.0)
    b0_lmax_mk = score_lookup.get(("B0", len_lmax, "mk_niah"), 0.0)
    b0_lmax_vt2 = score_lookup.get(("B0", len_lmax, "vt2"), 0.0)

    retention_t = (t_lmax / t_ctrl) if t_ctrl > 0 else 0.0
    retention_b0 = (b0_lmax / b0_ctrl) if b0_ctrl > 0 else 0.0

    p1_pass = (
        t_lmax >= float(thresh["P1_lmax_overall_em"])
        and t_lmax_mk >= float(thresh["P1_lmax_mk_niah_em"])
        and t_lmax_vt2 >= float(thresh["P1_lmax_vt2_em"])
    )
    p2_pass = retention_t >= float(thresh["P2_retention_lmax_over_128k"])
    pair_2m = paired_lookup.get(len_2m, {"delta_em": 0.0, "mcnemar_p": 1.0})
    p3_pass = (
        float(pair_2m["delta_em"]) >= float(thresh["P3_paired_delta_2m"])
        and float(pair_2m["mcnemar_p"]) < float(thresh["P3_mcnemar_max_p"])
    )
    p4_pass = (
        identity_info["max_abs_diff_in_window"] == float(thresh["P4_max_abs_diff_in_window"])
        and bool(identity_info["active_past_l0"])
    )
    p5_pass = True

    subq_lmax_em = score_lookup.get(("SUBQ", len_lmax, "overall"))
    s1_pass: bool | None = None
    if subq_lmax_em is not None:
        s1_pass = (t_lmax - subq_lmax_em) >= float(thresh["S1_subq_margin"])

    native_extrap = (
        b0_2m >= float(thresh["K2_native_extrapolation_em"])
        and b0_lmax >= float(thresh["P1_lmax_overall_em"])
        and b0_lmax_mk >= float(thresh["P1_lmax_mk_niah_em"])
        and b0_lmax_vt2 >= float(thresh["P1_lmax_vt2_em"])
        and retention_b0 >= float(thresh["P2_retention_lmax_over_128k"])
    )

    if p1_pass and p2_pass and p3_pass and p4_pass and p5_pass:
        verdict = "BREAKTHROUGH"
        exit_code = 0
    elif native_extrap:
        verdict = "NATIVE_EXTRAPOLATION"
        exit_code = 0
    elif (t_lmax_mk >= float(thresh["P1_lmax_mk_niah_em"]) and p4_pass) or (
        t_2m >= float(thresh["P1_lmax_overall_em"]) and p3_pass and p4_pass
    ):
        verdict = "PARTIAL"
        exit_code = 1
    else:
        verdict = "FAIL"
        exit_code = 1

    entropy_data: dict[str, Any] = {"slope_B0": [], "slope_T": []}
    if entropy_path and entropy_path.is_file():
        entropy_data = json.loads(entropy_path.read_text(encoding="utf-8"))

    criteria = [
        {"id": "P1_overall", "threshold": thresh["P1_lmax_overall_em"], "value": round(t_lmax, 6), "pass": t_lmax >= thresh["P1_lmax_overall_em"]},
        {"id": "P1_mk_niah", "threshold": thresh["P1_lmax_mk_niah_em"], "value": round(t_lmax_mk, 6), "pass": t_lmax_mk >= thresh["P1_lmax_mk_niah_em"]},
        {"id": "P1_vt2", "threshold": thresh["P1_lmax_vt2_em"], "value": round(t_lmax_vt2, 6), "pass": t_lmax_vt2 >= thresh["P1_lmax_vt2_em"]},
        {"id": "P2_retention", "threshold": thresh["P2_retention_lmax_over_128k"], "value": round(retention_t, 6), "pass": p2_pass},
        {"id": "P3_paired_2m", "threshold": thresh["P3_paired_delta_2m"], "value": pair_2m["delta_em"], "mcnemar_p": pair_2m["mcnemar_p"], "pass": p3_pass},
        {"id": "P4_identity", "threshold": 0.0, "value": identity_info["max_abs_diff_in_window"], "active_past_l0": identity_info["active_past_l0"], "pass": p4_pass},
        {"id": "P5_alpha_lock", "threshold": "frozen_from_cal", "value": selected_alpha, "pass": p5_pass},
        {"id": "S1_subq_vs_T", "threshold": thresh["S1_subq_margin"], "value": None if subq_lmax_em is None else round(t_lmax - subq_lmax_em, 6), "pass": s1_pass},
    ]

    report = {
        "schema": "lock4m.report/v1",
        "prereg_sha256": prereg_sha,
        "fixtures_sha256": fixtures_combined_sha,
        "verifier_sha256": sha256_file(Path(__file__)),
        "model": {
            "model_id": prereg["model"]["model_id"],
            "model_rev": next(iter(model_revs), ""),
            "tokenizer_rev": next(iter(tok_revs), ""),
        },
        "patch": {
            "name": prereg["patch"]["name"],
            "alpha": selected_alpha,
            "l0": l0,
            "scope": expected_scope,
            "alpha_source": alpha_lock.get("alpha_source", "grid"),
            "alpha_analytic": alpha_lock.get("alpha_analytic"),
        },
        "results": results_rows,
        "paired": paired_rows,
        "retention": {
            "T_lmax_over_128k": round(retention_t, 6),
            "B0_lmax_over_128k": round(retention_b0, 6),
        },
        "identity": identity_info,
        "comparator": {
            "subq_savant_1_4": {
                "em_lmax": None if subq_lmax_em is None else round(subq_lmax_em, 6),
                "cost_usd": round(subq_cost_usd, 4),
                "raw_sha256": subq_raw_shas,
            }
        },
        "entropy": entropy_data,
        "criteria": criteria,
        "verdict": verdict,
        "integrity": {
            "pass": True,
            "errors": [],
            "run_files": run_file_hashes,
            "unparseable": unparseable_total,
            "fixture_mismatch": fixture_mismatch_count,
        },
    }
    return report, exit_code


def _format_mock_response(questions: Sequence[dict[str, Any]], error_indices: set[int]) -> str:
    lines: list[str] = []
    for q in questions:
        q_idx = int(q["q_index"])
        code = str(q["decoy_code"]) if q_idx in error_indices else str(q["expected"])
        lines.append(f"Q{q_idx}: {code}")
    return "\n".join(lines)


def run_builtin_selftest() -> dict[str, Any]:
    rope = audit_proportional_rope(head_dim=512, partial_rotary_factor=0.25, rope_theta=1_000_000.0)
    assert abs(rope["max_wavelength_tokens"] - 188.25296) < 0.05, rope
    assert rope["passes_horizon_thesis"] is True

    rng = np.random.default_rng(42)
    q = rng.standard_normal((64, 4, 32)).astype(np.float32)
    positions = np.arange(64, dtype=np.int64)
    q_patched = apply_horizon_np(q, positions, alpha=0.15, l0=32, scope="all_dims")
    assert float(np.max(np.abs(q_patched[:32] - q[:32]))) == 0.0
    assert float(np.max(np.abs(q_patched[32:] - q[32:]))) > 0.0

    assert abs(mcnemar_exact_p(20, 0) - 1.9073486328125e-06) < 1e-10
    w_lo, w_hi = wilson_ci_95(8, 10)
    assert abs(w_lo - 0.490) < 0.002 and abs(w_hi - 0.943) < 0.002

    with tempfile.TemporaryDirectory(prefix="lock4m_selftest_") as tmp:
        root = Path(tmp)
        prereg = {
            "schema": "lock4m.prereg/v1",
            "model": {"model_id": "google/gemma-4-26B-A4B-it"},
            "patch": {"name": "HORIZON", "scope": "all_dims", "l0": 64, "alpha_grid": [0.05, 0.15, 0.3]},
            "benchmark": {
                "name": "LOCK-4M-MINI",
                "seed": "selftest-v1",
                "lengths": {"control": 32, "ext_1m": 128, "ext_2m": 256, "lmax": 512},
                "questions_per_call": 16,
            },
            "thresholds": {
                "P1_lmax_overall_em": 0.8,
                "P1_lmax_mk_niah_em": 0.85,
                "P1_lmax_vt2_em": 0.6,
                "P2_retention_lmax_over_128k": 0.85,
                "P3_paired_delta_2m": 0.3,
                "P3_mcnemar_max_p": 0.001,
                "P4_max_abs_diff_in_window": 0.0,
                "K2_native_extrapolation_em": 0.8,
                "S1_subq_margin": -0.05,
            },
        }
        prereg_path = root / "prereg.json"
        prereg_path.write_text(json.dumps(prereg, indent=2), encoding="utf-8")
        prereg_sha = sha256_json(prereg)

        alpha_lock = {
            "prereg_sha256": prereg_sha,
            "selected_alpha": 0.15,
            "alpha_source": "grid",
            "alpha_analytic": 0.142,
            "grid_results": [
                {"alpha": 0.05, "em": 0.625},
                {"alpha": 0.15, "em": 0.9375},
                {"alpha": 0.3, "em": 0.8125},
            ],
        }
        alpha_lock_path = root / "alpha.json"
        alpha_lock_path.write_text(json.dumps(alpha_lock, indent=2), encoding="utf-8")

        manifest_paths: list[Path] = []
        run_lines: list[str] = []
        for length in (32, 128, 256, 512):
            gen = generate_locked_fixtures("test", length=length, num_haystacks=1, calls_per_haystack=2, seed="selftest-v1")
            m_path = root / f"fixtures_test_{length}.json"
            m_path.write_text(json.dumps(gen["manifest"]), encoding="utf-8")
            manifest_paths.append(m_path)
            for call in gen["manifest"]["calls"]:
                b0_errs = set(range(1, 15)) if length >= 256 else {16}
                t_errs = {16} if length == 512 else set()
                for cond, errs, alpha_val in (("B0", b0_errs, 0.0), ("T", t_errs, 0.15)):
                    run_lines.append(
                        json.dumps(
                            {
                                "fixture_id": call["fixture_id"],
                                "length": length,
                                "haystack_id": call["haystack_id"],
                                "cond": cond,
                                "model_rev": "mock-rev-1",
                                "tokenizer_rev": "mock-tok-1",
                                "patch": {"alpha": alpha_val, "l0": 64, "scope": "all_dims"},
                                "prompt_sha256": call["prompt_sha256"],
                                "output_text": _format_mock_response(call["questions"], errs),
                            }
                        )
                    )
        runs_path = root / "runs.jsonl"
        runs_path.write_text("\n".join(run_lines) + "\n", encoding="utf-8")

        ident_path = root / "identity.npz"
        np.savez(
            ident_path,
            l0=np.array(64, dtype=np.int64),
            alpha=np.array(0.15, dtype=np.float64),
            logits_patched_in=q_patched[:32],
            logits_unpatched_in=q[:32],
            logits_patched_past=q_patched[32:],
            logits_unpatched_past=q[32:],
        )

        report, code = audit_experiment(
            prereg_path=prereg_path,
            fixture_manifest_paths=manifest_paths,
            run_paths=[runs_path],
            identity_path=ident_path,
            alpha_lock_path=alpha_lock_path,
        )
        assert code == 0 and report["verdict"] == "BREAKTHROUGH", (code, report["verdict"])

        tampered_alpha_path = root / "alpha_tampered.json"
        tampered = dict(alpha_lock)
        tampered["selected_alpha"] = 0.3
        tampered_alpha_path.write_text(json.dumps(tampered), encoding="utf-8")
        bad_report, bad_code = audit_experiment(
            prereg_path=prereg_path,
            fixture_manifest_paths=manifest_paths,
            run_paths=[runs_path],
            identity_path=ident_path,
            alpha_lock_path=tampered_alpha_path,
        )
        assert bad_code == 2 and bad_report["verdict"] == "INTEGRITY_FAIL"

    return {
        "selftest": "PASS",
        "max_wavelength_tokens": round(rope["max_wavelength_tokens"], 5),
        "nope_fraction": rope["nope_fraction"],
        "breakthrough_check": "PASS",
        "tamper_detection_check": "PASS",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LOCK-4M deterministic verifier for The 188-Token Horizon.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("preflight", help="Run Gate G0 proportional-RoPE and memory/FLOP audit (zero GPU).")
    sub.add_parser("selftest", help="Run built-in CPU self-test including tamper-detection checks.")

    audit_p = sub.add_parser("audit", help="Audit locked fixtures, run JSONLs, alpha lock, and identity check.")
    audit_p.add_argument("--prereg", type=Path, required=True)
    audit_p.add_argument("--fixtures", type=Path, nargs="+", required=True)
    audit_p.add_argument("--runs", type=Path, nargs="+", required=True)
    audit_p.add_argument("--identity", type=Path, required=True)
    audit_p.add_argument("--alpha-lock", type=Path, required=True)
    audit_p.add_argument("--expected-prereg-sha", type=str, default=None)
    audit_p.add_argument("--entropy", type=Path, default=None)
    audit_p.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "preflight":
        report = build_g0_preflight_report()
        print(json.dumps(report, indent=2))
        return 0 if report["pass"] else 1
    if args.cmd == "selftest":
        summary = run_builtin_selftest()
        print(json.dumps(summary, indent=2))
        return 0

    report, exit_code = audit_experiment(
        prereg_path=args.prereg,
        fixture_manifest_paths=args.fixtures,
        run_paths=args.runs,
        identity_path=args.identity,
        alpha_lock_path=args.alpha_lock,
        expected_prereg_sha=args.expected_prereg_sha,
        entropy_path=args.entropy,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": report["verdict"], "exit_code": exit_code, "out": str(args.out)}, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
