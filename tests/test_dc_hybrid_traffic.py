"""
Unit tests for empirical datacenter traffic CDFs, cluster temporal trace loading,
Fat-Tree rack/pod/cross-pod locality, multi-step persistent flows, and leakage-free
Train / Validation / Test split isolation.
"""

from __future__ import annotations

import io
from pathlib import Path
import tarfile

import numpy as np
import pytest

from src.data.dc_traffic_loader import (
    ClusterTraceError,
    EmpiricalCDFError,
    SEED_RANGES,
    SplitLeakageError,
    derive_split_seed,
    discover_cluster_traces,
    discover_empirical_cdfs,
    get_builtin_empirical_cdf,
    load_cluster_temporal_trace,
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


LOCAL_EMPIRICAL_ROOT = Path(r"C:\Users\merte\Downloads\empirical-traffic-gen-master")
LOCAL_CLUSTER_ROOT = Path(r"C:\Users\merte\Downloads\clusterdata-master")


# --------------------------------------------------------------------------- #
# 1. Empirical Flow-Size CDF Parsing & Sampling
# --------------------------------------------------------------------------- #


def test_empirical_cdf_parsing_2col_and_3col_and_inverse_sampling(tmp_path: Path):
    cdf_2col = tmp_path / "DCTCP_CDF"
    cdf_2col.write_text("# comment\n0 0\n10000 0.5\n1000000 1.0\n", encoding="utf-8")
    loaded = load_empirical_cdf(cdf_2col)
    assert loaded.source_kind == "file"
    assert loaded.min_bytes == 0.0
    assert loaded.max_bytes == 1_000_000.0
    assert np.isclose(loaded.inverse_cdf(0.25), 5000.0)
    assert np.isclose(loaded.inverse_cdf(0.75), 505_000.0)

    # 3-column variant (<val> <count> <cdf>)
    cdf_3col = tmp_path / "VARIANT_CDF"
    cdf_3col.write_text("0 1 0.0\n500 10 0.5\n5000 10 1.0\n", encoding="utf-8")
    loaded3 = load_empirical_cdf(cdf_3col)
    assert np.isclose(loaded3.inverse_cdf(0.5), 500.0)

    # Isolated RNG determinism
    s1 = loaded.sample_bytes(np.random.RandomState(123), size=32)
    s2 = loaded.sample_bytes(np.random.RandomState(123), size=32)
    np.testing.assert_allclose(s1, s2)


@pytest.mark.parametrize(
    "bad_content",
    [
        "",
        "0 0.0\n100 0.5\n",  # truncated (final prob < 0.999)
        "0 0.0\n100 0.6\n200 0.4\n300 1.0\n",  # non-monotonic prob
        "-10 0.0\n100 1.0\n",  # negative flow size
        "0 0.0\nabc 1.0\n",  # non-numeric
        "0 0.0 0.5 1.0\n",  # wrong column count
    ],
)
def test_empirical_cdf_rejects_malformed_files(tmp_path: Path, bad_content: str):
    bad_file = tmp_path / "BAD_CDF"
    bad_file.write_text(bad_content, encoding="utf-8")
    with pytest.raises(EmpiricalCDFError):
        load_empirical_cdf(bad_file)


def test_empirical_cdf_missing_file_raises_without_fallback(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        resolve_empirical_cdf("dctcp_web_search", root_dir=tmp_path, allow_fallback=False)

    fb = resolve_empirical_cdf("dctcp_web_search", root_dir=tmp_path, allow_fallback=True)
    assert fb.source_kind == "builtin_fallback"
    assert fb.name == "DCTCP_CDF"


# --------------------------------------------------------------------------- #
# 2. Cluster Temporal Trace Loaders & Leakage-Free Splits
# --------------------------------------------------------------------------- #


def _make_synthetic_pai_csv(path: Path, n_rows: int = 300) -> Path:
    lines = ["job_id,num_inst,submit_time,num_cpu,num_gpu,gpu_type,duration,user"]
    for i in range(n_rows):
        t = i * 300  # 1 event every 5 minutes -> 300 chronological buckets
        # Periodic wave + spike every 40 bins
        inst = 2.0 + 3.0 * (1.0 + np.sin(2.0 * np.pi * (i % 24) / 24.0))
        if i % 40 == 0 and i > 0:
            inst *= 8.0
        user = f"user_{i % 15}"
        lines.append(f"{i},{inst:.2f},{t},4,1,T4,600,{user}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_pai_qps_and_lora_trace_loaders(tmp_path: Path):
    # PAI CSV
    pai_csv = _make_synthetic_pai_csv(tmp_path / "pai.csv", n_rows=120)
    pai_trace = load_pai_job_trace(pai_csv, bucket_seconds=300)
    assert pai_trace.length == 120
    assert np.all(np.isfinite(pai_trace.load_factors))
    assert bool(np.any(pai_trace.burst_flags))
    weights = pai_trace.map_entity_weights_to_hosts(["h_0_0_0", "h_0_0_1", "h_1_0_0", "h_1_0_1"])
    assert np.isclose(sum(weights.values()), 1.0)

    # GenAI QPS tar.gz streaming without disk extraction
    qps_tar = tmp_path / "qps.tar.gz"
    csv_body = ["timestamp_anon,value,container_ip,request_type"]
    for i in range(60):
        val = 0.2 + (2.5 if i in (15, 45) else 0.1 * (i % 5))
        csv_body.append(f"{1700000000 + i * 60},{val:.3f},ip_{i % 6},Generative Requests")
    raw_bytes = ("\n".join(csv_body) + "\n").encode("utf-8")
    with tarfile.open(qps_tar, "w:gz") as tf:
        info = tarfile.TarInfo(name="qps.csv")
        info.size = len(raw_bytes)
        tf.addfile(info, io.BytesIO(raw_bytes))

    qps_trace = load_genai_qps_trace(qps_tar, bucket_seconds=60)
    assert qps_trace.length == 60
    assert qps_trace.trace_kind == "genai_qps"
    assert bool(np.any(qps_trace.burst_flags))

    # LoRA request CSV
    lora_csv = tmp_path / "lora.csv"
    lora_lines = ["gmt_create,predict_type,groupId"]
    for i in range(40):
        day = 1 + (i // 24)
        hour = i % 24
        lora_lines.append(f"2024-11-{day:02d} {hour:02d}:00:00,TXT_2_IMG,G{i % 8:03d}")
    lora_csv.write_text("\n".join(lora_lines) + "\n", encoding="utf-8")
    lora_trace = load_lora_request_trace(lora_csv, bucket_seconds=3600)
    assert lora_trace.length == 40
    assert lora_trace.trace_kind == "lora_requests"


def test_cluster_trace_rejects_bad_schema(tmp_path: Path):
    bad = tmp_path / "bad.csv"
    bad.write_text("col_a,col_b\n1,2\n3,4\n", encoding="utf-8")
    with pytest.raises(ClusterTraceError):
        load_pai_job_trace(bad)


def test_leakage_free_chronological_splits_and_seed_ranges(tmp_path: Path):
    pai_csv = _make_synthetic_pai_csv(tmp_path / "pai.csv", n_rows=200)
    trace = load_pai_job_trace(pai_csv, bucket_seconds=300)
    splits = split_temporal_trace(trace, train_ratio=0.70, val_ratio=0.15, embargo_steps=3)

    tr, va, te = splits["train"], splits["val"], splits["test"]
    assert tr.global_end_idx + 3 == va.global_start_idx
    assert va.global_end_idx + 3 == te.global_start_idx
    assert tr.timestamps_s[-1] < va.timestamps_s[0]
    assert va.timestamps_s[-1] < te.timestamps_s[0]
    tr.assert_disjoint(va)
    va.assert_disjoint(te)
    tr.assert_disjoint(te)

    # Strict bounds when loop=False; strictly within-split wrap when loop=True
    with pytest.raises(IndexError):
        va.get_step(va.length, loop=False)
    assert va.get_step(va.length, loop=True) == va.get_step(0, loop=False)

    # Exclusive seed ranges
    for name in ("train", "val", "test"):
        s = derive_split_seed(name, 5)
        assert validate_seed_for_split(s, name) == s
    with pytest.raises(SplitLeakageError):
        validate_seed_for_split(SEED_RANGES["train"][0], "val")
    with pytest.raises(SplitLeakageError):
        validate_seed_for_split(SEED_RANGES["val"][0], "test")


# --------------------------------------------------------------------------- #
# 3. Hybrid TrafficGenerator: Locality, Persistence, Topology & Compatibility
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("k", [4, 6])
def test_fattree_locality_distribution_and_persistent_elephants(k: int, tmp_path: Path):
    topo = FatTreeTopology(k=k)
    pai_csv = _make_synthetic_pai_csv(tmp_path / f"pai_k{k}.csv", n_rows=150)
    splits = split_temporal_trace(load_pai_job_trace(pai_csv, bucket_seconds=300))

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
    seen_flow_ids = {}
    carried_count = 0

    for step in range(40):
        demands = gen.generate_step_demands()
        assert len(demands) > 0
        for d in demands:
            assert d.src != d.dst
            assert d.flow_size_bytes is not None and d.flow_size_bytes >= 1
            assert d.locality_tier in tier_counts
            assert 5.0 <= d.demand_mbps <= 950.0
            if d.flow_id in seen_flow_ids:
                carried_count += 1
            else:
                seen_flow_ids[d.flow_id] = step
                tier_counts[d.locality_tier] += 1

    total_new = sum(tier_counts.values())
    assert total_new > 100
    assert carried_count > 0, "Expected multi-step persistent flows to carry over across steps"
    # Verify all 3 Fat-Tree locality tiers are actively represented
    assert tier_counts["intra_rack"] / total_new > 0.12
    assert tier_counts["intra_pod"] / total_new > 0.12
    assert tier_counts["inter_pod"] / total_new > 0.30


def test_hybrid_traffic_compatible_with_wan_topologies():
    for topo_name in ("abilene", "nsfnet"):
        topo = TopologyFactory.create(topo_name)
        gen = TrafficGenerator(
            hosts=topo.hosts,
            seed=101,
            empirical_cdf=get_builtin_empirical_cdf("VL2_CDF"),
        )
        gen.set_workload_profile("vl2_data_mining")
        demands = gen.generate_step_demands()
        assert len(demands) > 0
        assert all(d.locality_tier == "wan_or_flat" for d in demands)
        assert all(d.src in topo.hosts and d.dst in topo.hosts and d.src != d.dst for d in demands)


def test_split_seed_enforcement_rejects_cross_split_leakage(tmp_path: Path):
    topo = FatTreeTopology(k=4)
    pai_csv = _make_synthetic_pai_csv(tmp_path / "pai.csv", n_rows=120)
    splits = split_temporal_trace(load_pai_job_trace(pai_csv, bucket_seconds=300))

    # Passing a train seed with val split must fail loudly
    with pytest.raises(SplitLeakageError):
        TrafficGenerator(
            hosts=topo.hosts,
            seed=42,
            temporal_split=splits["val"],
            enforce_split_seed=True,
        )

    # Passing mismatched split name vs temporal_split must fail loudly
    with pytest.raises(SplitLeakageError):
        TrafficGenerator(
            hosts=topo.hosts,
            seed=derive_split_seed("val", 0),
            temporal_split=splits["val"],
            split="test",
            enforce_split_seed=True,
        )


def test_green_network_env_hybrid_dc_integration(tmp_path: Path):
    pai_csv = _make_synthetic_pai_csv(tmp_path / "pai.csv", n_rows=150)
    splits = split_temporal_trace(load_pai_job_trace(pai_csv, bucket_seconds=300))

    env = GreenNetworkEnv(
        topology_type="fattree_k4",
        traffic_source="hybrid_dc",
        real_traffic_split="val",
        hybrid_temporal_split=splits["val"],
        hybrid_empirical_cdf=get_builtin_empirical_cdf("DCTCP_CDF"),
        max_steps_per_episode=12,
    )
    # Out-of-split seed must be rejected
    with pytest.raises(SplitLeakageError):
        env.reset(seed=42)

    val_seed = derive_split_seed("val", 3)
    obs, info = env.reset(seed=val_seed)
    assert info["traffic_source"] == "hybrid_dc"
    assert info["hybrid_split"] == "val"
    assert np.all(np.isfinite(obs))

    for _ in range(5):
        obs, reward, terminated, truncated, step_info = env.step(7)
        assert np.all(np.isfinite(obs))
        assert np.isfinite(reward)
        assert step_info["traffic_source"] == "hybrid_dc"


# --------------------------------------------------------------------------- #
# 4. Real Local Dataset Integration (Runs when local datasets are present)
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(
    not (LOCAL_EMPIRICAL_ROOT.exists() and LOCAL_CLUSTER_ROOT.exists()),
    reason="Local empirical-traffic-gen-master / clusterdata-master directories not present",
)
def test_real_local_datasets_end_to_end():
    cdfs = discover_empirical_cdfs(LOCAL_EMPIRICAL_ROOT)
    assert set(cdfs.keys()) == {"DCTCP_CDF", "VL2_CDF", "FB_CDF"}
    assert cdfs["DCTCP_CDF"].source_kind == "file"
    assert cdfs["VL2_CDF"].max_bytes == 1e9

    traces = discover_cluster_traces(LOCAL_CLUSTER_ROOT)
    assert "pai_jobs" in traces
    assert "genai_qps" in traces
    assert "lora_requests" in traces

    pai_trace = load_cluster_temporal_trace(LOCAL_CLUSTER_ROOT, trace_kind="pai_jobs", bucket_seconds=300)
    assert pai_trace.length > 500
    splits = split_temporal_trace(pai_trace, train_ratio=0.70, val_ratio=0.15, embargo_steps=4)
    splits["train"].assert_disjoint(splits["val"])
    splits["val"].assert_disjoint(splits["test"])

    qps_trace = load_cluster_temporal_trace(LOCAL_CLUSTER_ROOT, trace_kind="genai_qps", bucket_seconds=60)
    assert qps_trace.length > 100
