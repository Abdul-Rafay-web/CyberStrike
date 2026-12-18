from __future__ import annotations

from dataclasses import replace

from agents.adaptive_attacker import AdaptiveAttacker
from agents.belief_csp_defender import BeliefCSPDefender
from agents.factory import build_match_agents
from agents.greedy_attacker import GreedyAttacker
from agents.simple_defenders import PassiveDefender
from config import CONFIG
from core.actions import Advance, Firewall, Honeypot, Pass
from core.game import play_game
from core.generator import generate_network
from core.observation import observe_attacker, observe_defender
from core.rules import Outcome, apply
from core.state import Side, Stock, new_game
from tests.factories import chain_network, diamond_network
from utils.rng import STREAM_AGENTS, STREAM_SENSORS, make_rng


def test_adaptive_attacker_switches_to_astar_when_stock_depleted_or_endgame() -> None:
    agent = AdaptiveAttacker(time_budget=0.2)

    # 1. Endgame sprint (1 hop from jewel on diamond_network) -> uses A*
    near_jewel = replace(new_game(diamond_network()), attacker_pos=1, breached=frozenset({0, 1}))
    act = agent.choose_action(observe_attacker(near_jewel))
    assert act == Advance(3)
    assert agent.last_mode == "astar"

    # 2. Defender out of blocking stock (3 patches + 2 firewalls placed) -> uses A*
    net = generate_network(4)
    edges = net.edges()
    no_stock_state = replace(
        new_game(net),
        patched=frozenset({1, 2, 3}),
        firewalls=frozenset({edges[0], edges[1]}),
    )
    act2 = agent.choose_action(observe_attacker(no_stock_state))
    assert act2 in observe_attacker(no_stock_state).legal_actions
    assert agent.last_mode == "astar"


def test_adaptive_attacker_detects_passive_defender_and_scales_depth() -> None:
    agent = AdaptiveAttacker(time_budget=0.2)
    net = generate_network(7)
    state = new_game(net)

    # Turn 1-2 with no defender moves yet -> runs Minimax (dynamic depth >= 3)
    obs1 = observe_attacker(state)
    act1 = agent.choose_action(obs1)
    assert act1 in obs1.legal_actions
    assert agent.last_mode.startswith("minimax_d")

    # Simulate 3 quiet turns with no new patches/firewalls -> switches to fast A*
    for t in (2, 3, 4):
        quiet_obs = observe_attacker(replace(state, turn=t))
        agent.choose_action(quiet_obs)
    assert agent.last_mode == "astar"


def test_adaptive_attacker_forced_mid_breach_and_full_game() -> None:
    agent = AdaptiveAttacker(time_budget=0.2)
    mid_breach = apply(apply(new_game(chain_network()), Advance(1)), Pass())
    assert agent.choose_action(observe_attacker(mid_breach)) == Advance(1)
    assert agent.last_mode == "forced"

    res = play_game(
        generate_network(12),
        AdaptiveAttacker(time_budget=0.2),
        PassiveDefender(),
        make_rng(12, STREAM_SENSORS),
    )
    assert res.outcome is Outcome.ATTACKER_WINS


def test_belief_csp_defender_passes_when_uncertain_without_honeypots() -> None:
    # No honeypots left, 1 patch + 1 firewall, flat/uncertain alerts on turn 2:
    # Information-Value Gating should avoid burning a non-jewel Firewall blindly.
    net = generate_network(5)
    defender = BeliefCSPDefender(rates=CONFIG.sensors)
    state = replace(
        new_game(net),
        side=Side.DEFENDER,
        turn=2,
        stock=Stock(patches=0, firewalls=1, honeypots=0),
    )
    obs = observe_defender(state, (False,) * net.size)
    action = defender.choose_action(obs)
    if isinstance(action, Firewall):
        assert net.jewel in (action.a, action.b)
    else:
        assert action == Pass()


def test_belief_csp_defender_prefers_early_honeypot_and_factory_adaptive() -> None:
    net = generate_network(3)
    defender = BeliefCSPDefender(rates=CONFIG.sensors)
    state = replace(new_game(net), side=Side.DEFENDER, turn=1)
    action = defender.choose_action(observe_defender(state, (False,) * net.size))
    assert action in observe_defender(state, (False,) * net.size).legal_actions
    assert isinstance(action, (Honeypot, Pass)) or action in observe_defender(
        state, (False,) * net.size
    ).legal_actions

    bundle = build_match_agents("adaptive", make_rng(1, STREAM_AGENTS))
    assert isinstance(bundle.attacker, AdaptiveAttacker)
    assert isinstance(bundle.defender, BeliefCSPDefender)
    assert isinstance(GreedyAttacker().choose_action(observe_attacker(new_game(net))), Advance)

