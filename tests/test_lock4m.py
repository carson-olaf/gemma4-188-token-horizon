from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from horizon_core import (
    GEMMA4_26B_A4B_SPEC,
    GEMMA4_E4B_SPEC,
    apply_horizon_np,
    audit_proportional_rope,
    build_g0_preflight_report,
    generate_locked_fixtures,
    horizon_scale_np,
    neox_nope_dim_mask,
    project_compute_and_memory,
    sha256_json,
)
from horizon_vllm_patch import patch_rope_class
from run_quadrillion_llm import estimate_subq_cost_usd, main as runner_main
from verify_llm_bet import (
    audit_experiment,
    mcnemar_exact_p,
    parse_locked_answers,
    run_builtin_selftest,
    wilson_ci_95,
)


def _toy_gemma4_global_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    positions: np.ndarray,
    alpha: float,
    l0: int,
    scope: str = "all_dims",
) -> np.ndarray:
    q_scaled = apply_horizon_np(q, positions=positions, alpha=alpha, l0=l0, scope=scope)
    seq_len, n_heads, head_dim = q_scaled.shape
    scale = 1.0 / math.sqrt(head_dim)
    out = np.zeros_like(q_scaled)
    causal = np.triu(np.full((seq_len, seq_len), -1e9, dtype=np.float64), k=1)
    for h in range(n_heads):
        kv_h = h % k.shape[1]
        logits = (q_scaled[:, h, :].astype(np.float64) @ k[:, kv_h, :].astype(np.float64).T) * scale + causal
        logits -= np.max(logits, axis=-1, keepdims=True)
        weights = np.exp(logits)
        weights /= np.sum(weights, axis=-1, keepdims=True)
        out[:, h, :] = (weights @ v[:, kv_h, :].astype(np.float64)).astype(q_scaled.dtype)
    return out


def test_proportional_rope_188_token_horizon() -> None:
    audit = audit_proportional_rope(head_dim=512, partial_rotary_factor=0.25, rope_theta=1_000_000.0)
    assert audit["rotated_pairs"] == 64
    assert audit["nope_pairs"] == 192
    assert audit["rotated_dims"] == 128
    assert audit["nope_dims"] == 384
    assert audit["nope_fraction"] == 0.75
    assert abs(audit["max_wavelength_tokens"] - 188.25296) < 0.05
    assert audit["passes_horizon_thesis"] is True

    mask = neox_nope_dim_mask(head_dim=512, partial_rotary_factor=0.25)
    assert not np.any(mask[:64])
    assert np.all(mask[64:256])
    assert not np.any(mask[256:320])
    assert np.all(mask[320:512])


def test_g0_preflight_and_kv_budget() -> None:
    report = build_g0_preflight_report([GEMMA4_26B_A4B_SPEC.model_id, GEMMA4_E4B_SPEC.model_id])
    assert report["pass"] is True
    proj_26b = project_compute_and_memory(GEMMA4_26B_A4B_SPEC, lengths=[1_048_576, 3_932_160])
    assert proj_26b["bytes_per_tok_k_only_bf16"] == 10_240
    assert proj_26b["bytes_per_tok_separate_bf16"] == 20_480
    assert proj_26b["bytes_per_tok_compact_kv_bf16"] == 12_800
    assert proj_26b["lengths"][0]["global_kv_k_only_bf16_gb"] == 10.0


def test_horizon_patch_bit_exact_in_window_and_active_past_l0() -> None:
    rng = np.random.default_rng(7)
    seq_len, l0 = 64, 32
    q = rng.standard_normal((seq_len, 4, 32)).astype(np.float32)
    k = rng.standard_normal((seq_len, 2, 32)).astype(np.float32)
    v = k.copy()
    positions = np.arange(seq_len, dtype=np.int64)

    out_base = _toy_gemma4_global_attention(q, k, v, positions, alpha=0.0, l0=l0)
    out_all = _toy_gemma4_global_attention(q, k, v, positions, alpha=0.2, l0=l0, scope="all_dims")
    out_nope = _toy_gemma4_global_attention(q, k, v, positions, alpha=0.2, l0=l0, scope="nope_only")

    assert float(np.max(np.abs(out_all[:l0] - out_base[:l0]))) == 0.0
    assert float(np.max(np.abs(out_nope[:l0] - out_base[:l0]))) == 0.0
    assert float(np.max(np.abs(out_all[l0:] - out_base[l0:]))) > 1e-4
    assert float(np.max(np.abs(out_nope[l0:] - out_base[l0:]))) > 1e-4

    scales = horizon_scale_np(positions, alpha=0.2, l0=l0)
    assert np.all(scales[:l0] == 1.0)
    assert abs(scales[63] - (1.0 + 0.2 * math.log(64.0 / 32.0))) < 1e-12


def test_fixture_determinism_disjoint_wordlists_and_constraints() -> None:
    a = generate_locked_fixtures("test", length=1024, num_haystacks=1, calls_per_haystack=2, seed="det-1")
    b = generate_locked_fixtures("test", length=1024, num_haystacks=1, calls_per_haystack=2, seed="det-1")
    assert a["manifest"]["fixtures_sha256"] == b["manifest"]["fixtures_sha256"]

    cal = generate_locked_fixtures("cal", length=1024, num_haystacks=1, calls_per_haystack=1, seed="det-1")
    cal_keys = {q["key"] for c in cal["manifest"]["calls"] for q in c["questions"]}
    test_keys = {q["key"] for c in a["manifest"]["calls"] for q in c["questions"]}
    assert cal_keys.isdisjoint(test_keys)

    for call in a["manifest"]["calls"]:
        qs = call["questions"]
        assert len(qs) == 16
        assert len({q["depth_bin"] for q in qs}) == 16
        mk = [q for q in qs if q["task"] == "mk_niah"]
        vt = [q for q in qs if q["task"] == "vt2"]
        assert len(mk) == 12 and len(vt) == 4
        for q in mk:
            parts_k = q["key"].split("-")
            parts_d = q["decoy_key"].split("-")
            diffs = sum(1 for x, y in zip(parts_k, parts_d) if x != y)
            assert diffs == 1
        for q in vt:
            assert q["hop_separation_fraction"] >= 0.24


def test_stats_and_strict_parser() -> None:
    assert abs(mcnemar_exact_p(20, 0) - 1.9073486328125e-06) < 1e-10
    lo, hi = wilson_ci_95(8, 10)
    assert abs(lo - 0.490) < 0.002
    assert abs(hi - 0.943) < 0.002

    raw = "Q1: 1234567\nQ1: 9999999\nQ2: 7654321 extra\nQ3: 1111111\nThe answer to Q4 is 2222222\n"
    parsed, bad = parse_locked_answers(raw, num_questions=16)
    assert parsed == {1: "1234567", 3: "1111111"}
    assert bad == 2


def test_builtin_selftest_and_mock_e2e(tmp_path: Path) -> None:
    summary = run_builtin_selftest()
    assert summary["selftest"] == "PASS"

    prereg_src = Path(__file__).resolve().parent.parent / "prereg.json"
    out_dir = tmp_path / "e2e"
    rc = runner_main(["mock-e2e", "--prereg", str(prereg_src), "--out-dir", str(out_dir)])
    assert rc == 0
    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["verdict"] == "BREAKTHROUGH"
    assert report["integrity"]["pass"] is True
    assert report["identity"]["max_abs_diff_in_window"] == 0.0
    assert report["identity"]["active_past_l0"] is True


def test_adversarial_corruption_triggers_integrity_fail(tmp_path: Path) -> None:
    prereg_src = Path(__file__).resolve().parent.parent / "prereg.json"
    work = tmp_path / "adv"
    rc = runner_main(["mock-e2e", "--prereg", str(prereg_src), "--out-dir", str(work)])
    assert rc == 0

    prereg_path = work / "prereg_mini.json"
    manifests = sorted((work / "fixtures").glob("fixtures_test_*.json"))
    runs_dir = work / "runs"
    ident_path = work / "identity.npz"
    alpha_path = work / "alpha.json"

    bad_sha_report, code = audit_experiment(
        prereg_path=prereg_path,
        fixture_manifest_paths=manifests,
        run_paths=[runs_dir],
        identity_path=ident_path,
        alpha_lock_path=alpha_path,
        expected_prereg_sha="0" * 64,
    )
    assert code == 2 and bad_sha_report["verdict"] == "INTEGRITY_FAIL"

    dup_file = runs_dir / "dup.jsonl"
    first_line = (runs_dir / "T_2048.jsonl").read_text(encoding="utf-8").splitlines()[0]
    dup_file.write_text(first_line + "\n", encoding="utf-8")
    dup_report, dup_code = audit_experiment(
        prereg_path=prereg_path,
        fixture_manifest_paths=manifests,
        run_paths=[runs_dir],
        identity_path=ident_path,
        alpha_lock_path=alpha_path,
    )
    dup_file.unlink()
    assert dup_code == 2 and dup_report["verdict"] == "INTEGRITY_FAIL"

    bad_ident = work / "bad_identity.npz"
    orig_ident = np.load(ident_path)
    perturbed = orig_ident["logits_patched_in"].copy()
    perturbed[0, 0, 0] += 1e-5
    np.savez(
        bad_ident,
        l0=orig_ident["l0"],
        alpha=orig_ident["alpha"],
        logits_patched_in=perturbed,
        logits_unpatched_in=orig_ident["logits_unpatched_in"],
        logits_patched_past=orig_ident["logits_patched_past"],
        logits_unpatched_past=orig_ident["logits_unpatched_past"],
    )
    ident_report, ident_code = audit_experiment(
        prereg_path=prereg_path,
        fixture_manifest_paths=manifests,
        run_paths=[runs_dir],
        identity_path=bad_ident,
        alpha_lock_path=alpha_path,
    )
    assert ident_code == 1 and ident_report["verdict"] == "FAIL"

    tampered_alpha = work / "tampered_alpha.json"
    alpha_obj = json.loads(alpha_path.read_text(encoding="utf-8"))
    alpha_obj["selected_alpha"] = 0.3
    tampered_alpha.write_text(json.dumps(alpha_obj), encoding="utf-8")
    alpha_report, alpha_code = audit_experiment(
        prereg_path=prereg_path,
        fixture_manifest_paths=manifests,
        run_paths=[runs_dir],
        identity_path=ident_path,
        alpha_lock_path=tampered_alpha,
    )
    assert alpha_code == 2 and alpha_report["verdict"] == "INTEGRITY_FAIL"


def test_subq_budget_guard_refuses_overspend(tmp_path: Path) -> None:
    prereg_src = Path(__file__).resolve().parent.parent / "prereg.json"
    expensive_manifest = tmp_path / "expensive.json"
    fake_calls = [{"fixture_id": f"f-{i}", "length": 4_000_000, "haystack_id": "h0", "prompt_sha256": "a", "questions": []} for i in range(40)]
    payload = {"schema": "lock4m.fixtures/v1", "length": 4_000_000, "calls": fake_calls}
    payload["fixtures_sha256"] = sha256_json(payload)
    expensive_manifest.write_text(json.dumps(payload), encoding="utf-8")

    assert estimate_subq_cost_usd([payload]) > 15.0
    rc = runner_main(
        [
            "subq",
            "--prereg",
            str(prereg_src),
            "--manifests",
            str(expensive_manifest),
            "--engine",
            "live",
            "--max-usd",
            "12.0",
            "--out",
            str(tmp_path / "subq.jsonl"),
        ]
    )
    assert rc == 2


def test_vllm_rope_patch_hook_and_colab_notebook_integrity() -> None:
    class FakeGemma4RoPE:
        def __init__(self, head_size: int) -> None:
            self.head_size = head_size

        def forward(
            self,
            positions: np.ndarray,
            query: np.ndarray,
            key: np.ndarray | None = None,
        ) -> tuple[np.ndarray, np.ndarray | None]:
            return query.copy(), (None if key is None else key.copy())

    patch_rope_class(FakeGemma4RoPE, alpha=0.2, l0=32, scope="all_dims", global_head_dim=512)
    global_rope = FakeGemma4RoPE(head_size=512)
    sliding_rope = FakeGemma4RoPE(head_size=256)

    rng = np.random.default_rng(11)
    q_glob = rng.standard_normal((16, 4 * 512)).astype(np.float32)
    k_glob = rng.standard_normal((16, 2 * 512)).astype(np.float32)
    pos_in = np.arange(0, 16, dtype=np.int64)
    pos_past = np.arange(32, 48, dtype=np.int64)

    q_in_out, k_in_out = global_rope.forward(pos_in, q_glob, k_glob)
    assert float(np.max(np.abs(q_in_out - q_glob))) == 0.0
    assert float(np.max(np.abs(k_in_out - k_glob))) == 0.0

    q_past_out, k_past_out = global_rope.forward(pos_past, q_glob, k_glob)
    assert float(np.max(np.abs(q_past_out - q_glob))) > 1e-4
    assert float(np.max(np.abs(k_past_out - k_glob))) == 0.0

    q_kw_out, k_kw_out = global_rope.forward(positions=pos_past, query=q_glob, key=None)
    assert float(np.max(np.abs(q_kw_out - q_past_out))) == 0.0
    assert k_kw_out is None

    q_pos2_out, k_pos2_out = global_rope.forward(pos_past, q_glob)
    assert float(np.max(np.abs(q_pos2_out - q_past_out))) == 0.0
    assert k_pos2_out is None

    q_slide = rng.standard_normal((16, 4 * 256)).astype(np.float32)
    k_slide = rng.standard_normal((16, 2 * 256)).astype(np.float32)
    q_slide_out, k_slide_out = sliding_rope.forward(pos_past, q_slide, k_slide)
    assert float(np.max(np.abs(q_slide_out - q_slide))) == 0.0
    assert float(np.max(np.abs(k_slide_out - k_slide))) == 0.0

    nb_path = Path(__file__).resolve().parent.parent / "colab_e4b_rehearsal.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 5
    raw_nb = nb_path.read_text(encoding="utf-8")
    assert ("/" + "Users/") not in raw_nb
    assert "bb6b8917e3eb9fe075d83865e0bb21f630b7001d2cc531e6d82ac53f403b6403" in raw_nb
