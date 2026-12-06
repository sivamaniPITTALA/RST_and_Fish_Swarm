"""
pso_rst.py
=============================================================================
Implementation of PSO-RST (Particle Swarm Optimization for Rough Set Feature Selection)
according to:
- X. Wang, J. Yang, X. Teng, W. Xia, and R. Jensen (2007),
  "Feature selection based on rough sets and particle swarm optimization",
  Pattern Recognition Letters, vol. 28, no. 4, pp. 459–471.
- Su & Guo (2017), Section 5 benchmark comparison (PSO-RST).

Key Features:
1. Binary PSO representation X_i in {0, 1}^|C|.
2. Independent stochastic velocity update with inertia weight damping (w: 0.9 -> 0.4).
3. Sigmoid velocity-displacement transfer function S(V) with velocity clamping.
4. Composite fitness function balancing dependency quality and subset compactness:
      Fitness(R) = alpha * gamma_R(D) + (1 - alpha) * (|C| - |R|) / |C|
5. Preserves and updates personal best (pbest) and swarm global best (gbest).
6. Early stopping when minimal valid reduct condition is reached.
=============================================================================
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Optional, Dict, Any
from rst_core import (
    calculate_dependency,
    find_core_attributes,
    FastRSTEvaluator
)


class PSO_RST:
    """
    Particle Swarm Optimization based on Rough Set Theory (Wang et al., 2007).
    """
    def __init__(
        self,
        df: pd.DataFrame,
        condition_attributes: List[str],
        decision_attribute: str,
        num_particles: int = 30,
        max_iter: int = 50,
        w_max: float = 0.9,
        w_min: float = 0.4,
        c1: float = 2.0,
        c2: float = 2.0,
        v_max: float = 4.0,
        alpha: float = 0.9,
        verbose: bool = False
    ):
        self.df = df
        self.cond_attrs = list(condition_attributes)
        self.dec_attr = decision_attribute
        self.num_particles = num_particles
        self.max_iter = max_iter
        self.w_max = w_max
        self.w_min = w_min
        self.c1 = c1
        self.c2 = c2
        self.v_max = v_max
        self.alpha = alpha  # Weight for dependency vs attribute reduction ratio
        self.verbose = verbose

        self.evaluator = FastRSTEvaluator(df, self.cond_attrs, self.dec_attr)
        self.gamma_c = self.evaluator.gamma_c
        self.D = self.evaluator.n_features

        # Core attributes
        self.core = find_core_attributes(
            df, self.cond_attrs, self.dec_attr, self.gamma_c, self.evaluator
        )
        self.core_indices = [self.evaluator.attr_to_idx[a] for a in self.core]

    def _eval_particle(self, binary_pos: np.ndarray) -> Tuple[float, float, int]:
        """
        Evaluates a particle position.
        Returns: (composite_fitness, dependency_gamma, cardinality)
        """
        selected_indices = [j for j in range(self.D) if binary_pos[j] == 1]
        cardinality = len(selected_indices)
        if cardinality == 0:
            return 0.0, 0.0, 0

        gamma = self.evaluator.eval_indices(selected_indices)

        # Composite fitness function from Wang et al. (2007):
        # Fitness(R) = alpha * gamma_R(D) + (1 - alpha) * (|C| - |R|) / |C|
        fitness = self.alpha * gamma + (1.0 - self.alpha) * ((self.D - cardinality) / self.D)
        return fitness, gamma, cardinality

    def run(self) -> Dict[str, Any]:
        """
        Executes PSO-RST.
        Returns the best minimal reduct found by the swarm.
        """
        # Step 1: Check if Core alone is a valid reduct
        core_gamma = self.evaluator.eval_indices(self.core_indices)
        if np.isclose(core_gamma, self.gamma_c, atol=1e-5):
            if self.verbose:
                print(f"[PSO-RST] Core alone satisfies gamma_C: {self.core}")
            return {
                'reduct': self.core,
                'cardinality': len(self.core),
                'dependency': core_gamma,
                'core_features': self.core
            }

        # Step 2: Initialize particle positions and velocities
        X = np.random.randint(0, 2, size=(self.num_particles, self.D))
        # Ensure at least 1 feature is selected per particle
        for i in range(self.num_particles):
            if X[i].sum() == 0:
                X[i, np.random.randint(0, self.D)] = 1
            # Optional: initialize Core bits to 1
            for c_idx in self.core_indices:
                X[i, c_idx] = 1

        V = np.random.uniform(-self.v_max, self.v_max, size=(self.num_particles, self.D))

        # Track personal bests and global best
        pbest_X = X.copy()
        pbest_fit = np.zeros(self.num_particles)
        pbest_gamma = np.zeros(self.num_particles)

        gbest_X = None
        gbest_fit = -1.0
        gbest_gamma = 0.0
        gbest_card = self.D

        best_valid_reduct_X = None
        best_valid_card = self.D + 1

        # Evaluate initial swarm
        for i in range(self.num_particles):
            fit, gamma, card = self._eval_particle(X[i])
            pbest_fit[i] = fit
            pbest_gamma[i] = gamma

            if fit > gbest_fit:
                gbest_fit = fit
                gbest_X = X[i].copy()
                gbest_gamma = gamma
                gbest_card = card

            if np.isclose(gamma, self.gamma_c, atol=1e-5) and card < best_valid_card:
                best_valid_reduct_X = X[i].copy()
                best_valid_card = card

        # Swarm iteration loop
        for t in range(1, self.max_iter + 1):
            # Dynamic inertia weight
            w = self.w_max - ((self.w_max - self.w_min) / self.max_iter) * t

            # Independent random matrices for dimension-wise stochasticity
            r1 = np.random.rand(self.num_particles, self.D)
            r2 = np.random.rand(self.num_particles, self.D)

            # Velocity update
            V = w * V + self.c1 * r1 * (pbest_X - X) + self.c2 * r2 * (gbest_X - X)
            V = np.clip(V, -self.v_max, self.v_max)

            # Sigmoid transfer function
            prob = 1.0 / (1.0 + np.exp(-V))
            X = (np.random.rand(self.num_particles, self.D) < prob).astype(int)

            # Update fitnesses
            for i in range(self.num_particles):
                # Ensure core attributes remain fixed
                for c_idx in self.core_indices:
                    X[i, c_idx] = 1

                fit, gamma, card = self._eval_particle(X[i])

                # Update pbest
                if fit > pbest_fit[i]:
                    pbest_fit[i] = fit
                    pbest_gamma[i] = gamma
                    pbest_X[i] = X[i].copy()

                # Update gbest
                if fit > gbest_fit:
                    gbest_fit = fit
                    gbest_X = X[i].copy()
                    gbest_gamma = gamma
                    gbest_card = card

                # Check for valid reduct with smaller cardinality
                if np.isclose(gamma, self.gamma_c, atol=1e-5):
                    if card < best_valid_card:
                        best_valid_reduct_X = X[i].copy()
                        best_valid_card = card
                        if self.verbose:
                            print(f"[PSO-RST] New best valid reduct at gen {t}: {card} features")

            # Early stopping if global best is a valid reduct of very small size
            if best_valid_reduct_X is not None and best_valid_card <= max(len(self.core) + 1, 3) and t > 15:
                break

        # If a valid reduct was found during search, return it; otherwise return gbest
        final_X = best_valid_reduct_X if best_valid_reduct_X is not None else gbest_X
        selected_attrs = [self.evaluator.cond_attrs[j] for j in range(self.D) if final_X[j] == 1]
        final_gamma = self.evaluator.eval_attributes(selected_attrs)

        return {
            'reduct': selected_attrs,
            'cardinality': len(selected_attrs),
            'dependency': final_gamma,
            'core_features': self.core
        }


def run_pso_rst(
    df: pd.DataFrame,
    cond_attrs: List[str],
    dec_attr: str,
    num_particles: int = 30,
    max_iter: int = 50,
    **kwargs
) -> List[str]:
    """Convenience function returning the attribute reduct list."""
    optimizer = PSO_RST(
        df, cond_attrs, dec_attr, num_particles=num_particles, max_iter=max_iter, **kwargs
    )
    result = optimizer.run()
    return result['reduct']
