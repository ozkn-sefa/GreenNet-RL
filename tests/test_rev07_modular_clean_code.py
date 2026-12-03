"""Targeted tests for REV-07 (CC-01 through CC-06): modular routing/reward engines,
traffic quota accounting, centralized topology factory, and baseline thresholds/link-level mapping.
"""

import numpy as np
import pytest

from src.env.green_network_env import GreenNetworkEnv
from src.env.routing_engine import FlowRoutingEngine
from src.env.reward_engine import GreenRewardEngine
from src.network.topology import (
    AbileneTopology,
    FatTreeTopology,
    NSFNETTopology,
    TopologyFactory,
    resolve_topology_name,
)
from src.network.traffic import TrafficGenerator
from src.agents.baselines import ThresholdLoadAgent, resolve_action


def test_cc01_modular_engines_attached_and_deterministic():
    """CC-01: GreenNetworkEnv delegates to typed FlowRoutingEngine and GreenRewardEngine deterministically."""
    env_a = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=10)
    env_b = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=10)
    assert isinstance(env_a.routing_engine, FlowRoutingEngine)
    assert isinstance(env_a.reward_engine, GreenRewardEngine)

    obs_a, _ = env_a.reset(seed=777)
    obs_b, _ = env_b.reset(seed=777)
    assert np.allclose(obs_a, obs_b)
    for act in (7, 3, 0, 7, 2):
        oa, ra, ta, tra, ia = env_a.step(act)
        ob, rb, tb, trb, ib = env_b.step(act)
        assert np.allclose(oa, ob)
        assert ra == pytest.approx(rb)
        assert ia["reward_components"] == ib["reward_components"]
        assert ia["total_power_w"] == ib["total_power_w"]
        assert ia["avg_delay_ms"] == ib["avg_delay_ms"]


def test_cc02_rejected_inter_pod_demands_do_not_consume_host_quota():
    """CC-02: Rejected inter-pod candidates must not starve intra-pod flow generation."""
    hosts = [f"h_{p}_{e}_{h}" for p in range(4) for e in range(2) for h in range(2)]
    # inter_pod_ratio=0.0 rejects every inter-pod candidate; previously this exhausted host quotas prematurely.
    gen = TrafficGenerator(hosts=hosts, inter_pod_ratio=0.0, seed=42)
    gen.set_intensity(1.0)
    demands = gen.generate_step_demands(active_flow_count=12)
    assert len(demands) >= 10
    for d in demands:
        assert d.src.split("_")[1] == d.dst.split("_")[1]


def test_cc03_cc04_topology_factory_aliases_capacity_and_explicit_rejection():
    """CC-03/04: Centralized topology specs reject unknown names and map abilene_wan to AbileneTopology."""
    assert resolve_topology_name("k4") == "fattree_k4"
    assert resolve_topology_name("k6") == "fattree_k6"
    assert resolve_topology_name("abilene_wan") == "abilene"
    assert resolve_topology_name("nsfnet_wan") == "nsfnet"

    assert isinstance(TopologyFactory.create("abilene_wan"), AbileneTopology)
    assert TopologyFactory.default_capacity_mbps("abilene") == 2500.0
    assert isinstance(TopologyFactory.create("fattree_k6"), FatTreeTopology)
    assert isinstance(TopologyFactory.create("nsfnet"), NSFNETTopology)

    with pytest.raises(ValueError, match="Unsupported topology_type"):
        TopologyFactory.create("unknown_topology_xyz")
    with pytest.raises(ValueError, match="link_capacity_mbps must be positive"):
        TopologyFactory.create("fattree_k4", link_capacity_mbps=0.0)


def test_cc05_threshold_agent_uses_configured_thresholds_and_link_level_mapping():
    """CC-05: ThresholdLoadAgent honors low_thresh/high_thresh and resolves link-level sleeping actions."""
    env_k4 = GreenNetworkEnv(topology_type="fattree_k4", k=4)
    strict = ThresholdLoadAgent(low_thresh=0.05, high_thresh=0.15, env=env_k4)
    relaxed = ThresholdLoadAgent(low_thresh=0.40, high_thresh=0.80, env=env_k4)

    obs = np.zeros(env_k4.observation_space.shape, dtype=np.float32)
    obs[-2] = 0.25  # 2500 Mbps normalized
    assert strict.predict(obs) == strict.actions[3]    # >= 0.15 -> full capacity
    assert relaxed.predict(obs) == relaxed.actions[0]  # < 0.40 -> lowest capacity

    with pytest.raises(ValueError):
        ThresholdLoadAgent(low_thresh=0.6, high_thresh=0.4, env=env_k4)

    # Link-level action mapping ranks by sleeping link count (action 0 = 3 sleeping, action 7 = 0 sleeping)
    env_link = GreenNetworkEnv(topology_type="abilene", green_mode="link_level", traffic_source="synthetic")
    a_low = resolve_action(env_link, 1)
    a_full = resolve_action(env_link, 4)
    assert len(env_link.sleeping_links[a_low]) > len(env_link.sleeping_links[a_full])
    assert len(env_link.sleeping_links[a_full]) == 0

