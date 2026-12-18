from __future__ import annotations

from agents.greedy_attacker import GreedyAttacker
from config import CONFIG, GameConfig, SearchConfig
from core.actions import Action
from core.observation import AttackerObservation
from search.astar import astar
from search.evaluation import EvalWeights
from search.minimax import SearchReport, iterative_search
from search.model import state_from_observation
from search.problem import problem_from_observation


class AdaptiveAttacker:
    """Chooses automatically between fast A* and Minimax lookahead based on the situation."""

    name = "adaptive attacker"

    def __init__(
        self,
        time_budget: float = CONFIG.search.time_budget_seconds,
        weights: EvalWeights | None = None,
        game: GameConfig = CONFIG.game,
        search: SearchConfig = CONFIG.search,
    ) -> None:
        self._time_budget = time_budget
        self._weights = weights
        self._game = game
        self._search = search
        self._greedy = GreedyAttacker(game)
        self._last_defenses_seen = 0
        self._quiet_turns = 0
        self.last_mode: str = "astar"
        self.last_report: SearchReport | None = None

    def _update_opponent_model(self, observation: AttackerObservation) -> None:
        seen = len(observation.patched) + len(observation.firewalls)
        if observation.turn > 1:
            if seen > self._last_defenses_seen:
                self._quiet_turns = 0
            else:
                self._quiet_turns += 1
        self._last_defenses_seen = seen

    def _defender_out_of_blocking_stock(self, observation: AttackerObservation) -> bool:
        return (
            len(observation.patched) >= self._game.stock.patches
            and len(observation.firewalls) >= self._game.stock.firewalls
        )

    def choose_action(self, observation: AttackerObservation) -> Action:
        options = observation.legal_actions
        if len(options) == 1:
            self.last_mode = "forced"
            self.last_report = None
            return options[0]

        self._update_opponent_model(observation)

        # Measure cheapest remaining A* cost for endgame detection
        route = astar(problem_from_observation(observation, self._game))
        endgame = (route.cost is not None and route.cost <= 2) or (
            observation.turn >= self._game.turn_limit - 3
        )

        # Use fast A* when lookahead cannot help or defender is passive
        if (
            self._defender_out_of_blocking_stock(observation)
            or endgame
            or self._quiet_turns >= 3
        ):
            self.last_mode = "astar"
            self.last_report = None
            return self._greedy.choose_action(observation)

        # Dynamic depth scaling: go deeper when branching or remaining stock is small
        stock_left = (self._game.stock.patches - len(observation.patched)) + (
            self._game.stock.firewalls - len(observation.firewalls)
        )
        depth = 5 if (len(options) <= 3 or stock_left <= 2) else 3

        state = state_from_observation(observation, self._game)
        report = iterative_search(
            state,
            max_depth=depth,
            time_budget=self._time_budget,
            pruning=True,
            game=self._game,
            search=self._search,
            weights=self._weights,
        )
        self.last_report = report
        self.last_mode = f"minimax_d{report.depth}"
        if report.action not in options:
            raise RuntimeError("the adaptive planner proposed a move that is not legal")
        return report.action
