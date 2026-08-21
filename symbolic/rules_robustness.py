# STL-style robustness computation utilities. Self-implemented (no rtamt dependency). Follows the quantitative semantics of Signal Temporal Logic: real-valued robustness indicating how strongly a formula is satisfied (positive) or violated (negative). Convention for empty sequences: min over empty window returns -inf (vacuously true for always), max over empty window returns -inf (no witness for eventually).

import math
from typing import Sequence


def rho_not(rho: float) -> float:
    # Negation robustness: rho(!phi) = -rho(phi). Args: rho = robustness value of the inner formula. Returns: negated robustness.
    return -rho


def rho_and(rho1: float, rho2: float) -> float:
    # Conjunction robustness: rho(phi && psi) = min(rho(phi), rho(psi)). The conjunction is only as strong as its weakest conjunct. Args: rho1 = robustness of the first sub-formula, rho2 = robustness of the second sub-formula. Returns: minimum of the two robustness values.
    return min(rho1, rho2)


def rho_or(rho1: float, rho2: float) -> float:
    # Disjunction robustness: rho(phi || psi) = max(rho(phi), rho(psi)). The disjunction is as strong as its strongest disjunct. Args: rho1 = robustness of the first sub-formula, rho2 = robustness of the second sub-formula. Returns: maximum of the two robustness values.
    return max(rho1, rho2)


def rho_always(sequence: Sequence[float], a: int, b: int) -> float:
    # Always_[a,b] robustness: minimum over the time window. rho(Always_[a,b] phi) = min_{t in [a,b]} rho(phi, t). Args: sequence = time series of per-sample robustness values, a = window start index (inclusive), b = window end index (inclusive). Returns: minimum robustness in sequence[a:b+1]; returns -inf for an empty window.
    window = sequence[a:b + 1]
    if len(window) == 0:
        return float('-inf')
    return min(window)


def rho_eventually(sequence: Sequence[float], a: int, b: int) -> float:
    # Eventually_[a,b] robustness: maximum over the time window. rho(Eventually_[a,b] phi) = max_{t in [a,b]} rho(phi, t). Args: sequence = time series of per-sample robustness values, a = window start index (inclusive), b = window end index (inclusive). Returns: maximum robustness in sequence[a:b+1]; returns -inf for an empty window.
    window = sequence[a:b + 1]
    if len(window) == 0:
        return float('-inf')
    return max(window)


def rho_implies(rho1: float, rho2: float) -> float:
    # Implication robustness: rho(phi -> psi) = max(-rho(phi), rho(psi)). Derived from the equivalence: phi -> psi  <=>  !phi || psi. Args: rho1 = robustness of the antecedent (phi), rho2 = robustness of the consequent (psi). Returns: implication robustness: positive when antecedent is strongly violated or consequent is strongly satisfied.
    return max(-rho1, rho2)
