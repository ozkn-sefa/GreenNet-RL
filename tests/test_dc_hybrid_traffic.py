"""
Unit & integration tests for empirical datacenter flow-size CDFs (DCTCP, VL2, FB_Hadoop),
Alibaba-style cluster temporal envelopes, Fat-Tree k=4/k=6 locality & NSFNET compatibility,
config.json-driven leakage-free Train/Val/Test splits, and RL-05 causal slope guarantees.
"""

from __future__ import annotations

import io
from pathlib import Path
import tarfile

import numpy as np
import pytest

from src.config import get_config_section
from src.data import (
    ClusterTraceError,
    EmpiricalCDFError,
    SplitLeakageError,
    build_alibaba_cluster_envelope,
    derive_split_seed,
    get_builtin_empirical_cdf,
    get_seed_ranges,
    get_split_defaults,
    load_empirical_cdf,
    load_genai_qps_trace,
    load_lora_request_trace,
    load_pai_job_trace,
    resolve_empirical_cdf,
    split_temporal_trace,
    validate_seed_for_split,
)
from src.env.green_network_env import GreenNetworkEnv
from src.network.topology import FatTreeTopology, TopologyFactory
from src.network.traffic import LocalityConfig, TrafficGenerator


# --------------------------------------------------------------------------- #
# 1. Empirical Heavy-Tailed CDFs (DCTCP, VL2, FB_Hadoop)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("profile", ["dctcp", "vl2", "fb_hadoop"])
def test_builtin_empirical_cdfs_are_heavy_tailed_finite_and_deterministic(profile: str):
    cdf = get_builtin_empirical_cdf(profile)
    assert cdf.source_kind == "builtin_empirical"
    assert cdf.min_bytes >= 0.0
    assert cdf.max_bytes > cdf.min_bytes
    assert cdf.mean_bytes > 0.0

    s1 = cdf.sample_bytes(np.random.RandomState(42), size=2000)
    s2 = cdf.sample_bytes(np.random.RandomState(42), size=2000)
    np.testing.assert_allclose(s1, s2)
    assert np.all(np.isfinite(s1))
    assert np.all(s1 >= 0.0)
    # Heavy-tail property: p99 far exceeds median
    assert float(np.percentile(s1, 99)) > 10.0 * max(1.0, float(np.median(s1)))


def test_empirical_cdf_file_parsing_and_malformed_rejection(tmp_path: Path):
    cdf_file = tmp_path / "DCTCP_CDF"
    cdf_file.write_text("# header\n0 0.0\n10000 0.5\n1000000 1.0\n", encoding="utf-8")
    loaded = load_empirical_cdf(cdf_file)
    assert loaded.source_kind == "file"
    assert np.isclose(loaded.inverse_cdf(0.25), 5000.0)
    assert np.isclose(loaded.inverse_cdf(0.75), 505_000.0)

    for bad in ("", "0 0.0\n100 0.5\n", "0 0.0\n100 0.7\n200 0.3\n300 1.0\n", "-5 0.0\n100 1.0\n", "0 0\nabc 1\n"):
        bf = tmp_path / "BAD_CDF"
        bf.write_text(bad, encoding="utf-8")
        with pytest.raises(EmpiricalCDFError):
            load_empirical_cdf(bf)

    with pytest.raises(FileNotFoundError):
        resolve_empirical_cdf("dctcp_web_search", root_dir=tmp_path / "missing", allow_fallback=False)


# --------------------------------------------------------------------------- #
# 2. Cluster Envelopes, Stream Loaders & Config-Driven Leakage-Free Splits
# --------------------------------------------------------------------------- #


def test_config_driven_split_defaults_and_zero_overlap():
    cfg_splits = get_config_section("splits")
    defaults = get_split_defaults()
    assert defaults["train_ratio"] == pytest.approx(cfg_splits["train_ratio"])
    assert defaults["val_ratio"] == pytest.approx(cfg_splits["val_ratio"])
    assert defaults["embargo_steps"] == int(cfg_splits["embargo_steps"])
    assert get_seed_ranges()["train"] == tuple(cfg_splits["seed_ranges"]["train"])
    assert get_seed_ranges()["val"] == tuple(cfg_splits["seed_ranges"]["val"])
    assert get_seed_ranges()["test"] == tuple(cfg_splits["seed_ranges"]["test"])

    trace = build_alibaba_cluster_envelope(num_bins=300, bucket_seconds=300, seed=42)
    assert trace.trace_kind == "alibaba_envelope"
    assert np.all(np.isfinite(trace.load_factors))
    assert bool(np.any(trace.burst_flags))

    splits = split_temporal_trace(trace)
    tr, va, te = splits["train"], splits["val"], splits["test"]
    embargo = defaults["embargo_steps"]
    assert tr.global_end_idx + embargo == va.global_start_idx
    assert va.global_end_idx + embargo == te.global_start_idx
    assert tr.timestamps_s[-1] < va.timestamps_s[0]
    assert va.timestamps_s[-1] < te.timestamps_s[0]
    tr.assert_disjoint(va)
    va.assert_disjoint(te)
    tr.assert_disjoint(te)

    with pytest.raises(IndexError):
        va.get_step(va.length, loop=False)
    assert va.get_step(va.length, loop=True) == va.get_step(0, loop=False)

    for split_name in ("train", "val", "test"):
        s = derive_split_seed(split_name, 3)
        assert validate_seed_for_split(s, split_name) == s
    with pytest.raises(SplitLeakageError):
        validate_seed_for_split(derive_split_seed("train", 0), "val")
    with pytest.raises(SplitLeakageError):
        validate_seed_for_split(derive_split_seed("val", 0), "test")


def test_local_csv_and_tar_trace_stream_loaders(tmp_path: Path):
    pai_csv = tmp_path / "pai.csv"
    lines = ["job_id,num_inst,submit_time,num_cpu,num_gpu,gpu_type,duration,user"]
    for i in range(80):
        lines.append(f"{i},{2.0 + (i % 7)},{i * 300},4,1,T4,600,u_{i % 10}")
    pai_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pai_t = load_pai_job_trace(pai_csv, bucket_seconds=300)
    assert pai_t.length == 80

    qps_tar = tmp_path / "qps.tar.gz"
    q_lines = ["timestamp_anon,value,container_ip,request_type"] + [
        f"{1700000000 + i * 60},{0.2 + (2.0 if i == 20 else 0.1 * (i % 4)):.3f},ip_{i % 5},API"
        for i in range(40)
    ]
    raw = ("\n".join(q_lines) + "\n").encode("utf-8")
    with tarfile.open(qps_tar, "w:gz") as tf:
        info = tarfile.TarInfo(name="qps.csv")
        info.size = len(raw)
        tf.addfile(info, io.BytesIO(raw))
    assert load_genai_qps_trace(qps_tar, bucket_seconds=60).length == 40

    lora_csv = tmp_path / "lora.csv"
    l_lines = ["gmt_create,groupId"] + [f"2024-11-{1 + i // 24:02d} {i % 24:02d}:00:00,G{i % 5}" for i in range(36)]
    lora_csv.write_text("\n".join(l_lines) + "\n", encoding="utf-8")
    assert load_lora_request_trace(lora_csv, bucket_seconds=3600).length == 36

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ClusterTraceError):
        load_pai_job_trace(bad_csv)


# --------------------------------------------------------------------------- #
# 3. Fat-Tree k=4/k=6 Locality, NSFNET Compatibility & RL-05 Causal Slope
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("k", [4, 6])
def test_fattree_locality_tiers_and_persistent_elephant_flows(k: int):
    topo = FatTreeTopology(k=k)
    splits = split_temporal_trace(build_alibaba_cluster_envelope(num_bins=200))
    loc_cfg = LocalityConfig(intra_rack_prob=0.25, intra_pod_prob=0.25, inter_pod_prob=0.50)

    gen = TrafficGenerator(
        hosts=topo.hosts,
        seed=derive_split_seed("train", 7),
        empirical_cdf=get_builtin_empirical_cdf("DCTCP_CDF"),
        temporal_split=splits["train"],
        locality_config=loc_cfg,
        split="train",
        enforce_split_seed=True,
    )
    gen.set_workload_profile("hybrid_dc")

    tier_counts = {"intra_rack": 0, "intra_pod": 0, "inter_pod": 0}
    seen_ids = set()
    carried = 0

    for _ in range(35):
        demands = gen.generate_step_demands()
        assert len(demands) > 0
        for d in demands:
            assert d.src != d.dst
            assert d.flow_size_bytes is not None and d.flow_size_bytes >= 1
            assert d.locality_tier in tier_counts
            assert np.isfinite(d.demand_mbps) and 5.0 <= d.demand_mbps <= 950.0
            if d.flow_id in seen_ids:
                carried += 1
            else:
                seen_ids.add(d.flow_id)
                tier_counts[d.locality_tier] += 1

    total_new = sum(tier_counts.values())
    assert total_new > 80
    assert carried > 0
    assert tier_counts["intra_rack"] / total_new > 0.12
    assert tier_counts["intra_pod"] / total_new > 0.12
    assert tier_counts["inter_pod"] / total_new > 0.30


def test_hybrid_dc_compatible_with_nsfnet_topology():
    topo = TopologyFactory.create("nsfnet")
    gen = TrafficGenerator(
        hosts=topo.hosts,
        seed=derive_split_seed("val", 2),
        empirical_cdf=get_builtin_empirical_cdf("VL2_CDF"),
        split="val",
        enforce_split_seed=True,
    )
    gen.set_workload_profile("vl2_data_mining")
    demands = gen.generate_step_demands()
    assert len(demands) > 0
    assert all(d.locality_tier == "wan_or_flat" for d in demands)
    assert all(d.src in topo.hosts and d.dst in topo.hosts and d.src != d.dst for d in demands)


def test_hybrid_dc_env_enforces_causal_slope_no_future_lookahead_and_safefilter():
    env = GreenNetworkEnv(
        topology_type="fattree_k4",
        traffic_source="hybrid_dc",
        traffic_split="val",
        hybrid_cdf_name="dctcp",
        use_safety_filter=True,
        max_steps_per_episode=12,
    )
    # Out-of-split seed must fail closed
    with pytest.raises(SplitLeakageError):
        env.reset(seed=derive_split_seed("train", 0))

    obs, reset_info = env.reset(seed=derive_split_seed("val", 1))
    assert reset_info["traffic_source"] == "hybrid_dc"
    assert reset_info["hybrid_split"] == "val"
    assert np.all(np.isfinite(obs))

    called_steps = []
    orig_fn = env.traffic_gen.get_diurnal_factor

    def spy_diurnal(step: int) -> float:
        called_steps.append(int(step))
        return orig_fn(step)

    env.traffic_gen.get_diurnal_factor = spy_diurnal  # type: ignore[method-assign]

    for _ in range(6):
        obs, reward, terminated, truncated, info = env.step(0)
        assert np.all(np.isfinite(obs))
        assert np.isfinite(reward)
        assert info["traffic_source"] == "hybrid_dc"
        assert max(called_steps) <= env.current_step, (
            f"Causal violation: get_diurnal_factor peeked at step {max(called_steps)} > current_step {env.current_step}"
        )
