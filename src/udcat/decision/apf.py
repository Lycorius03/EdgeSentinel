# EdgeSentinel decision.apf — Artificial Potential Field planner: attractive force pulls agent toward goal, repulsive forces push away from obstacles.
from typing import List, Tuple

import numpy as np

from udcat.core.constants import (
    APF_ATTRACTIVE_GAIN,
    APF_REPULSIVE_GAIN,
    APF_INFLUENCE_DISTANCE,
)


class APFPlanner:
    # Artificial Potential Field obstacle-avoidance planner: attractive_gain pulls toward goal, repulsive_gain steers clear of obstacles within influence_distance.
    __slots__ = ("attractive_gain", "repulsive_gain", "influence_distance")

    def __init__(
        self,
        attractive_gain: float = APF_ATTRACTIVE_GAIN,
        repulsive_gain: float = APF_REPULSIVE_GAIN,
        influence_distance: float = APF_INFLUENCE_DISTANCE,
    ) -> None:
        # Initialise the APF planner with configurable attractive gain, repulsive gain, and obstacle influence distance.
        self.attractive_gain = attractive_gain
        self.repulsive_gain = repulsive_gain
        self.influence_distance = influence_distance

    # --- Public API ---

    def compute_force(
        self,
        current_pos: Tuple[float, float],
        goal_pos: Tuple[float, float],
        obstacles: List[Tuple[float, float]],
    ) -> Tuple[float, float]:
        # Compute total APF force vector (attractive + repulsive) and return as (fx, fy) tuple.
        current = np.array(current_pos, dtype=np.float64)
        goal = np.array(goal_pos, dtype=np.float64)

        f_total = self.attractive_force(current, goal)
        f_total += self._repulsive_sum(current, obstacles)

        return (float(f_total[0]), float(f_total[1]))

    def attractive_force(
        self,
        current: np.ndarray,
        goal: np.ndarray,
    ) -> np.ndarray:
        # Compute attractive force pulling toward goal: F_att = attractive_gain * (goal - current).
        return self.attractive_gain * (goal - current)

    def repulsive_force(
        self,
        current: np.ndarray,
        obstacle: np.ndarray,
    ) -> np.ndarray:
        # Compute repulsive force from a single obstacle using FIRAS formulation: zero if dist >= influence_distance or near-zero.
        diff = current - obstacle       # vector from obstacle to agent
        dist = np.linalg.norm(diff)

        if dist >= self.influence_distance or dist < 1e-9:
            return np.zeros(2, dtype=np.float64)

        direction = diff / dist  # unit vector away from obstacle

        # FIRAS formulation
        force_magnitude = (
            self.repulsive_gain
            * (1.0 / dist - 1.0 / self.influence_distance)
            * (1.0 / (dist * dist))
        )

        return force_magnitude * direction

    def total_force(
        self,
        current: np.ndarray,
        goal: np.ndarray,
        obstacles: List[np.ndarray],
    ) -> np.ndarray:
        # Compute total force (attractive + all repulsive); convenience alias accepting numpy arrays directly.
        f_total = self.attractive_force(current, goal)
        f_total += self._repulsive_sum(current, obstacles)
        return f_total

    # --- Internal helpers ---

    def _repulsive_sum(
        self,
        current: np.ndarray,
        obstacles: List,
    ) -> np.ndarray:
        # Sum repulsive forces from all obstacles; accepts list of tuples or numpy arrays.
        f_rep = np.zeros(2, dtype=np.float64)
        for obs in obstacles:
            obs_arr = np.asarray(obs, dtype=np.float64)
            f_rep += self.repulsive_force(current, obs_arr)
        return f_rep
