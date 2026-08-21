"""
R2 Target Switch Detector: independent arbitration for area burst events.

When a BURST area change coincides with a JUMP in position, the system
enters an observation window. Over the next W_obs frames, the trajectory
is classified as either a genuine target switch (requiring track reset)
or noise/interference (requiring confidence suppression).
"""

from typing import Dict, List, Optional
from udcat.core.types import SymbolTuple, DeltaBin, DetectState


class TargetSwitchDetector:
    """R2 arbitration: distinguishes genuine target switches from noise.

    Trigger condition: delta_A == BURST.
      - With delta_P in [STABLE, DRIFT]: genuine approach or recede,
        normal tracking continues.
      - With delta_P == JUMP: enter observation mode (W_obs frames).
      - With delta_P == TELEPORT: handled by R1, noted but not acted on here.

    Observation mode (W_obs frames after trigger):
      Convergent trajectory -> "genuine_target_switch" -> track_id_reset = True.
      Erratic trajectory      -> "noise_interference"   -> confidence suppression.

    Attributes:
        W_obs: Number of frames in the observation window (default 3).
    """

    def __init__(self, W_obs: int = 3, max_extension: int = 2):
        """Initialize the target switch detector.

        Args:
            W_obs: Observation window size in frames. Minimum 1.
            max_extension: Max extra frames allowed when convergence is
                           ambiguous (default 2).
        """
        self._W_obs = max(1, W_obs)
        self._max_extension = max(0, max_extension)

        # Observation state
        self._active: bool = False
        self._observation_count: int = 0
        self._observation_buffer: List[SymbolTuple] = []
        self._extension_count: int = 0

        # Results
        self._switch_detected: bool = False
        self._verdict: str = "NORMAL"
        self._track_id_reset: bool = False

    def evaluate(self, symbol_history: List[SymbolTuple]) -> Dict:
        """Evaluate the latest frame for R2 target-switch conditions.

        Must be called once per frame. The symbol_history should contain
        all recent symbols, with the most recent one at the end.

        Args:
            symbol_history: Full recent symbol history (most recent last).
                            Must have at least 1 entry.

        Returns:
            Dict with keys:
                active:             Whether currently in observation mode.
                observation_count:  Frames observed so far in this window.
                switch_detected:    True if a genuine switch was confirmed.
                verdict:            String verdict label.
                track_id_reset:     True if track state should be reset.
        """
        if not symbol_history:
            self._reset_state()
            return self._build_response()

        latest = symbol_history[-1]

        # ------------------------------------------------------------------
        # Case 1: Already in observation mode, collecting frames
        # ------------------------------------------------------------------
        if self._active:
            self._observation_count += 1
            self._observation_buffer.append(latest)

            if self._observation_count >= self._W_obs:
                # Observation window complete: evaluate
                result = self._check_convergence()

                if result is True:
                    # Clear convergence — genuine switch
                    self._verdict = "genuine_target_switch"
                    self._switch_detected = True
                    self._track_id_reset = True
                    self._active = False
                elif result is False:
                    # Clear non-convergence — noise/interference
                    self._verdict = "noise_interference"
                    self._switch_detected = False
                    self._track_id_reset = False
                    self._active = False
                else:  # None — ambiguous, extend observation if possible
                    if self._extension_count < self._max_extension:
                        self._extension_count += 1
                        # Stay active; next frame will re-trigger evaluation
                        self._verdict = "observing"
                    else:
                        # Max extension reached — treat as noise
                        self._verdict = "noise_interference"
                        self._switch_detected = False
                        self._track_id_reset = False
                        self._active = False

            return self._build_response()

        # ------------------------------------------------------------------
        # Case 2: Check for BURST trigger
        # ------------------------------------------------------------------
        if latest.delta_area == DeltaBin.BURST:
            dp = latest.delta_position

            if dp in (DeltaBin.STABLE, DeltaBin.DRIFT):
                # BURST with stable/drift position: genuine approach or recede.
                # Normal tracking.
                self._verdict = "genuine_approach_recede"
                self._switch_detected = False
                self._track_id_reset = False
                self._active = False
                self._observation_buffer.clear()
                self._observation_count = 0

            elif dp == DeltaBin.JUMP:
                # BURST + JUMP: ambiguous. Enter observation mode.
                # Count the trigger frame as the first observation.
                self._active = True
                self._observation_count = 1
                self._observation_buffer = [latest]
                self._extension_count = 0
                self._verdict = "observing"
                self._switch_detected = False
                self._track_id_reset = False

            else:  # TELEPORT
                # Already caught by R1 hard violation.
                self._verdict = "teleport_handled_by_R1"
                self._switch_detected = False
                self._track_id_reset = False
                self._active = False
                self._observation_buffer.clear()
                self._observation_count = 0

        else:
            # No BURST: normal frame, no action needed
            self._verdict = "NORMAL"
            self._switch_detected = False
            self._track_id_reset = False
            self._active = False
            self._observation_buffer.clear()
            self._observation_count = 0

        return self._build_response()

    def reset(self) -> None:
        """Clear all observation state (e.g., on track reinitialization)."""
        self._reset_state()

    def get_observation_status(self) -> Dict:
        """Return current observation window status without evaluating."""
        return self._build_response()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_convergence(self) -> Optional[bool]:
        """Check if the observation buffer shows trajectory convergence.

        Convergence heuristic: the delta_p values in the observation window
        must trend toward STABLE/DRIFT (decreasing jump magnitude), rather
        than requiring the last frame to already be stable.

        Uses half-window comparison: the second half of the observation
        must have lower average severity than the first half (negative
        trend), and at least one frame must be STABLE or DRIFT.

        Returns:
            True: trajectory is converging (genuine switch).
            False: trajectory is erratic (noise/interference).
            None: ambiguous — extend observation by 1-2 frames.
        """
        if len(self._observation_buffer) < self._W_obs:
            return False

        delta_ps = [s.delta_position for s in self._observation_buffer]

        # Map delta bins to numeric severity (0 = most stable, 3 = teleport)
        _SEVERITY = {
            DeltaBin.STABLE: 0,
            DeltaBin.DRIFT: 1,
            DeltaBin.JUMP: 2,
            DeltaBin.TELEPORT: 3,
        }
        severities = [_SEVERITY[d] for d in delta_ps]

        # Count frames that are already STABLE or DRIFT
        stable_count = sum(1 for d in delta_ps if _SEVERITY[d] <= 1)

        # No stabilizing frames at all — definitely not converging
        if stable_count == 0:
            return False

        # --- Trend analysis: compare first half vs second half ---
        mid = len(severities) // 2
        first_half = severities[:mid]
        second_half = severities[mid:]

        first_avg = sum(first_half) / max(mid, 1)
        second_avg = sum(second_half) / max(len(severities) - mid, 1)

        trend_decreasing = second_avg < first_avg
        majority_threshold = self._W_obs // 2 + 1  # ceil(W_obs / 2)

        # Clear convergence: strong decreasing trend + majority stable/drift
        if trend_decreasing and stable_count >= majority_threshold:
            return True

        # Clear non-convergence: severity is increasing (getting worse)
        if second_avg > first_avg + 0.3:
            return False

        # Ambiguous cases (extend observation):
        # - Decreasing trend but not enough stable frames yet
        # - Nearly flat but with some stabilizing frames
        if trend_decreasing and stable_count >= 1:
            return None

        if abs(second_avg - first_avg) <= 0.3 and stable_count >= majority_threshold // 2:
            return None

        return False

    def _reset_state(self) -> None:
        """Clear all internal state."""
        self._active = False
        self._observation_count = 0
        self._observation_buffer.clear()
        self._extension_count = 0
        self._switch_detected = False
        self._verdict = "NORMAL"
        self._track_id_reset = False

    def _build_response(self) -> Dict:
        """Build the standard response dict from current state."""
        return {
            "active": self._active,
            "observation_count": self._observation_count,
            "switch_detected": self._switch_detected,
            "verdict": self._verdict,
            "track_id_reset": self._track_id_reset,
        }
