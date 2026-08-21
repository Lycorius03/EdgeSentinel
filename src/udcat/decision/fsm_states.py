# decision.fsm_states: FSM state enum, events, and transition table for the decision module. Defines the finite state machine's states, events, and the lookup table that governs all legal transitions.

from enum import Enum
from typing import Dict, Tuple

from udcat.core.types import FSMState


# --- Events that can trigger a state transition ---

class FSMEvent(Enum):
    # Events consumed by the finite state machine.
    CONFIDENCE_LOW = "CONFIDENCE_LOW"
    CONFIDENCE_MID = "CONFIDENCE_MID"
    CONFIDENCE_HIGH = "CONFIDENCE_HIGH"
    TARGET_SWITCH = "TARGET_SWITCH"
    TIMEOUT = "TIMEOUT"
    RESET = "RESET"


# --- Transition table: (current_state, event) -> new_state ---

_TRANSITION_TABLE: Dict[Tuple[FSMState, FSMEvent], FSMState] = {
    # --- From INIT ---------------------------------------------------------
    (FSMState.INIT, FSMEvent.RESET):              FSMState.INIT,
    (FSMState.INIT, FSMEvent.CONFIDENCE_HIGH):    FSMState.TRACKING,
    (FSMState.INIT, FSMEvent.CONFIDENCE_MID):     FSMState.TRACKING_ATTENUATED,
    (FSMState.INIT, FSMEvent.CONFIDENCE_LOW):     FSMState.TARGET_REACQUIRE,
    (FSMState.INIT, FSMEvent.TARGET_SWITCH):      FSMState.INIT,

    # --- From TRACKING -----------------------------------------------------
    (FSMState.TRACKING, FSMEvent.CONFIDENCE_HIGH):    FSMState.TRACKING,
    (FSMState.TRACKING, FSMEvent.CONFIDENCE_MID):     FSMState.TRACKING_ATTENUATED,
    (FSMState.TRACKING, FSMEvent.CONFIDENCE_LOW):     FSMState.TARGET_REACQUIRE,
    (FSMState.TRACKING, FSMEvent.TARGET_SWITCH):      FSMState.TRACKING,
    (FSMState.TRACKING, FSMEvent.TIMEOUT):            FSMState.LOST,
    (FSMState.TRACKING, FSMEvent.RESET):              FSMState.INIT,

    # --- From TRACKING_ATTENUATED ------------------------------------------
    (FSMState.TRACKING_ATTENUATED, FSMEvent.CONFIDENCE_HIGH):   FSMState.TRACKING,
    (FSMState.TRACKING_ATTENUATED, FSMEvent.CONFIDENCE_MID):    FSMState.TRACKING_ATTENUATED,
    (FSMState.TRACKING_ATTENUATED, FSMEvent.CONFIDENCE_LOW):    FSMState.TARGET_REACQUIRE,
    (FSMState.TRACKING_ATTENUATED, FSMEvent.TARGET_SWITCH):     FSMState.TRACKING_ATTENUATED,
    (FSMState.TRACKING_ATTENUATED, FSMEvent.TIMEOUT):           FSMState.LOST,
    (FSMState.TRACKING_ATTENUATED, FSMEvent.RESET):             FSMState.INIT,

    # --- From TARGET_REACQUIRE --------------------------------------------
    (FSMState.TARGET_REACQUIRE, FSMEvent.CONFIDENCE_HIGH):   FSMState.TRACKING,
    (FSMState.TARGET_REACQUIRE, FSMEvent.CONFIDENCE_MID):    FSMState.TRACKING_ATTENUATED,
    (FSMState.TARGET_REACQUIRE, FSMEvent.CONFIDENCE_LOW):    FSMState.TARGET_REACQUIRE,
    (FSMState.TARGET_REACQUIRE, FSMEvent.TARGET_SWITCH):     FSMState.TARGET_REACQUIRE,
    (FSMState.TARGET_REACQUIRE, FSMEvent.TIMEOUT):           FSMState.LOST,
    (FSMState.TARGET_REACQUIRE, FSMEvent.RESET):             FSMState.INIT,

    # --- From LOST ---------------------------------------------------------
    (FSMState.LOST, FSMEvent.CONFIDENCE_HIGH):   FSMState.TRACKING,
    (FSMState.LOST, FSMEvent.CONFIDENCE_MID):    FSMState.TARGET_REACQUIRE,
    (FSMState.LOST, FSMEvent.CONFIDENCE_LOW):    FSMState.LOST,
    (FSMState.LOST, FSMEvent.TARGET_SWITCH):     FSMState.LOST,
    (FSMState.LOST, FSMEvent.TIMEOUT):           FSMState.LOST,
    (FSMState.LOST, FSMEvent.RESET):             FSMState.INIT,
}


# --- Public helpers ---

def transition(current_state: FSMState, event: FSMEvent) -> FSMState:
    # Look up the next state from the transition table. Args: current_state (current FSM state), event (triggering event). Returns the next FSMState (identity transition if no explicit transition defined).
    return _TRANSITION_TABLE.get((current_state, event), current_state)


def is_active_state(state: FSMState) -> bool:
    # Return True if the state represents an active tracking condition (TRACKING or TRACKING_ATTENUATED), where the system should continue to produce motor outputs.
    return state in (FSMState.TRACKING, FSMState.TRACKING_ATTENUATED)
