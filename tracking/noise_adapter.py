# tracking.noise_adapter — Uncertainty-driven adaptive measurement noise (NSA-KF R adaptation) for EdgeSentinel: R_t = R_base * (1 + k_R * u_t) * I_2, scaling measurement noise proportionally to reported detection uncertainty u_t.

import numpy as np


class NoiseAdapter:
    # Adapts the measurement noise covariance R based on detection uncertainty. R_base defines the minimum noise level; k_R controls how aggressively noise scales with u_t ∈ [0, 1]. Attributes: R_base (2x2 base covariance), k_R (adaptive scaling coefficient, default 1.0), _R_current (most recently computed adapted R).

    def __init__(self, R_base, k_R: float = 1.0) -> None:
        # Initialise the adapter with base noise and adaptive gain. Args: R_base (float or 2x2 diagonal array), k_R (scaling coefficient for uncertainty adaptation).
        if isinstance(R_base, np.ndarray):
            self.R_base = R_base.copy()
        else:
            self.R_base = float(R_base) * np.eye(2)
        self.k_R = k_R
        self._R_current = self.R_base.copy()

    # --- Adaptation ---
    @staticmethod
    def adapt(R_base, u_t: float, k_R: float) -> np.ndarray:
        # Compute the adapted measurement-noise covariance: R_t = R_base * (1 + k_R * u_t) * I_2x2. Args: R_base (float scalar or 2x2 array), u_t (detection uncertainty ∈ [0, 1]), k_R (adaptive coefficient). Returns R_t — shape (2,2) adapted diagonal covariance matrix.
        scale = 1.0 + k_R * u_t
        if isinstance(R_base, np.ndarray):
            base_sigma = float(np.mean(np.diag(R_base)))
        else:
            base_sigma = float(R_base)
        return np.diag([base_sigma * scale, base_sigma * scale])

    def update(self, u_t: float) -> np.ndarray:
        # Update internal adapted R and return it; convenience wrapper that calls static adapt() and caches result in self._R_current. Args: u_t (detection uncertainty ∈ [0, 1]). Returns the newly computed 2x2 adapted R.
        self._R_current = self.adapt(self.R_base, u_t, self.k_R)
        return self._R_current

    # --- Accessors ---
    def get_current_R(self) -> np.ndarray:
        # Return the most recently adapted measurement-noise covariance. Returns _R_current — shape (2,2) np.ndarray.
        return self._R_current.copy()

    def reset(self) -> None:
        # Reset the adapted R back to the base value R_base.
        self._R_current = self.R_base.copy()
