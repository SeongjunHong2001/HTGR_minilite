"""Experimental fixed-point coupling of cell gas inventory and coolant energy."""

import numpy as np

from .sim import Simulation


class PicardSimulation(Simulation):
    """Hold the pump, channel momentum, fuel solve and old-time properties fixed.

    Iterate only the EOS fractions, storage-corrected face flows and energy
    balance. The physical state advances once, after convergence.
    """

    def __init__(self, *args, relaxation=0.5, tolerance=1e-7, max_iterations=40, **kwargs):
        if not 0 < relaxation <= 1 or not 0 < tolerance < 1:
            raise ValueError("Expected 0 < relaxation <= 1 and 0 < tolerance < 1")
        if type(max_iterations) is not int or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        super().__init__(*args, **kwargs)
        self.relaxation = relaxation
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        self.last_iterations = 0
        self.last_eos_residual = 0.
        self._previous_fraction = None

    def _coolant_step(self, step, dt, state, capacity):
        # Extrapolation is only an initial guess. Never change the old inventory
        # used in (m_new - m_old) / dt during the fixed-point iteration.
        trial = self.mass_fraction
        if self._previous_fraction is not None:
            guess = trial + (trial - self._previous_fraction) * (dt / self.last_dt)
            if np.all(guess > 0):
                trial = guess
        for iteration in range(1, self.max_iterations + 1):
            result = self._coolant_at_fraction(step, dt, state, capacity, trial)
            target = self._eos_fraction(result[2])
            delta = target - trial
            # Test the unrelaxed residual at the same temperature and mass
            # used for storage. Keep the trial that actually balanced energy.
            residual = float(np.max(np.abs(delta) / target))
            if residual <= self.tolerance:
                self.last_iterations = iteration
                self.last_eos_residual = residual
                self._previous_fraction = self.mass_fraction
                return result
            trial = trial + self.relaxation * delta
        raise FloatingPointError(
            f"Picard failed after {self.max_iterations} iterations "
            f"(relative EOS residual {residual:.3g}, tolerance {self.tolerance:.3g})"
        )
