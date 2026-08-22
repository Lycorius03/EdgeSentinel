# decision.fsm: Finite State Machine manager for tracking state transitions in EdgeSentinel (created 2026-07-21, last modified 2026-07-21); consumes per-frame confidence values and optional switch-detection flags to drive the tracking FSM through its state graph, exposing helper predicates so the control module can decide whether to output motor commands and whether to attenuate them.

from typing import Any, Dict, Optional, Tuple

from udcat.core.types import FSMState

from udcat.decision.fsm_states import FSMEvent, is_active_state, transition


class FSMManager:
    # Manages the tracking finite state machine; on each frame the caller provides final_confidence and optional flags, the manager derives a confidence event, checks for target switches, transitions the state, and returns a status record; attributes: conf_threshold_low (boundary between LOW and MID confidence), conf_threshold_mid (boundary between MID and HIGH confidence), current_state (the active FSM state), previous_state (the state before the most recent transition), state_duration_frames (consecutive frames spent in current_state).

    __slots__ = (
        "conf_threshold_low",
        "conf_threshold_mid",
        "current_state",
        "previous_state",
        "state_duration_frames",
        "_hysteresis_counter",
        "_hysteresis_required_enter_reacq",
        "_hysteresis_required_leave_reacq",
        "_hysteresis_required_enter_lost",
        "_pending_event",
    )

    # --- Construction ---

    def __init__(self, config: Dict[str, Any]) -> None:
        # Initialise the FSM from project configuration, reading decision.conf_threshold_low and decision.conf_threshold_mid from config with fallbacks 0.3/0.6 respectively; config is the full project configuration dict (see common.config_loader.load_config).
        decision_cfg = config.get("decision", {})

        self.conf_threshold_low = float(
            decision_cfg.get("conf_threshold_low", 0.2)
        )
        self.conf_threshold_mid = float(
            decision_cfg.get("conf_threshold_mid", 0.5)
        )

        self.current_state = FSMState.INIT
        self.previous_state = FSMState.INIT
        self.state_duration_frames = 0
        # Hysteresis: require N consecutive consistent events before state change.
        # Configurable via decision.hysteresis_* so tuning no longer needs a code edit.
        self._hysteresis_counter = 0
        self._hysteresis_required_enter_reacq = int(
            decision_cfg.get("hysteresis_enter_reacq", 3))
        self._hysteresis_required_leave_reacq = int(
            decision_cfg.get("hysteresis_leave_reacq", 2))
        self._hysteresis_required_enter_lost = int(
            decision_cfg.get("hysteresis_enter_lost", 5))
        self._pending_event = None

    # --- Public API ---

    def update(
        self,
        final_confidence: float,
        switch_detected: bool = False,
        filter_passed: bool = True,
        r6_confirmed_lost: bool = False,
        r7_window_exhausted: bool = False,
    ) -> Dict[str, Any]:
        # Advance the FSM by one frame: (1) map final_confidence to a confidence event, (2) if switch_detected override with TARGET_SWITCH, (3) if filter_passed is False and we are in an active state inject CONFIDENCE_LOW to initiate reacquisition, (4) V2 B1: R7 window exhaustion overrides with TIMEOUT, else R6 confirmed loss overrides with CONFIDENCE_LOW, (5) look up the next state via the transition table, (6) update counters and return status dict with keys current_state (str), previous_state (str), transition_triggered (bool), transition_reason (str), state_duration_frames (int). r6_confirmed_lost: R6 rule confirms sustained loss (N frames no gated candidate) — drives REACQ entry. r7_window_exhausted: R7 rule exhausts W_max reacquisition window — drives LOST/RE-INIT.
        # 1. Derive confidence event
        event = self._confidence_event(final_confidence)

        # 2. Target-switch overrides confidence when a new target appears
        if switch_detected:
            event = FSMEvent.TARGET_SWITCH

        # 3. If the five-layer filter failed and we were actively tracking, force a low-confidence event to trigger reacquisition.
        if not filter_passed and is_active_state(self.current_state):
            event = FSMEvent.CONFIDENCE_LOW

        # 4. Rule-engine injection (V2 B1): R7 (later stage) wins over R6.
        if r7_window_exhausted:
            event = FSMEvent.TIMEOUT
        elif r6_confirmed_lost:
            event = FSMEvent.CONFIDENCE_LOW

        # 4. Hysteresis: only transition after N consecutive consistent events
        desired_next_state = transition(self.current_state, event)

        if desired_next_state != self.current_state:
            # This event would cause a state change — check hysteresis
            if event == self._pending_event:
                self._hysteresis_counter += 1
            else:
                self._pending_event = event
                self._hysteresis_counter = 1

            # Determine required hysteresis for this transition
            if r7_window_exhausted:
                # V2 B1: R7 是规则引擎的确定性判定（窗口耗尽），不套用抖动迟滞。
                required = 1
            elif desired_next_state == FSMState.TARGET_REACQUIRE:
                required = self._hysteresis_required_enter_reacq
            elif desired_next_state == FSMState.LOST:
                required = self._hysteresis_required_enter_lost
            elif self.current_state == FSMState.TARGET_REACQUIRE:
                required = self._hysteresis_required_leave_reacq
            else:
                required = 1  # No hysteresis for other transitions

            if self._hysteresis_counter >= required:
                next_state = desired_next_state
                self._pending_event = None
                self._hysteresis_counter = 0
            else:
                next_state = self.current_state  # Stay in current state
        else:
            # Event would keep us in same state — reset pending
            next_state = self.current_state
            if event != self._pending_event:
                self._pending_event = None
                self._hysteresis_counter = 0

        transition_triggered = next_state != self.current_state
        self.previous_state = self.current_state
        self.current_state = next_state

        if transition_triggered:
            self.state_duration_frames = 1
        else:
            self.state_duration_frames += 1

        return {
            "current_state": self.current_state.value,
            "previous_state": self.previous_state.value,
            "transition_triggered": transition_triggered,
            "transition_reason": event.value,
            "state_duration_frames": self.state_duration_frames,
        }

    def get_current_state(self) -> FSMState:
        # Return the current FSM state enum member.
        return self.current_state

    def should_output(self) -> bool:
        # Return True if the current state permits motor output; output is suppressed in LOST state.
        return self.current_state != FSMState.LOST

    def should_attenuate(self) -> bool:
        # Return True if motor commands should be attenuated; attenuation applies in TRACKING_ATTENUATED to reduce the magnitude of control actions when confidence is marginal.
        return self.current_state == FSMState.TRACKING_ATTENUATED

    # --- Internal helpers ---

    def _confidence_event(self, final_confidence: float) -> FSMEvent:
        # Map a confidence value to FSMEvent: CONFIDENCE_LOW if < conf_threshold_low, CONFIDENCE_MID if >= conf_threshold_low and < conf_threshold_mid, CONFIDENCE_HIGH if >= conf_threshold_mid.
        if final_confidence < self.conf_threshold_low:
            return FSMEvent.CONFIDENCE_LOW
        elif final_confidence < self.conf_threshold_mid:
            return FSMEvent.CONFIDENCE_MID
        else:
            return FSMEvent.CONFIDENCE_HIGH
