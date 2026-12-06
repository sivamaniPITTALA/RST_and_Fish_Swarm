"""
fsa_rst.py
=============================================================================
Implementation of the RFSA-RST (Restrained Fish Swarm Algorithm for Rough Set Theory)
according to the base research paper:
"A Novel Strategy for Minimum Attribute Reduction Based on Rough Set Theory
and Fish Swarm Algorithm" (Yuebin Su & Jin Guo, Computational Intelligence
and Neuroscience, Vol. 2017, Article ID 6573623, 7 pages).

Key Paper Features Implemented:
1. Core attribute pre-selection (Eq 3).
2. Level-by-level cardinality search (m = 1, 2, ..., n) guaranteeing minimal reduct.
3. Combinatorial integer encoding / decoding (Algorithm 1 / DetoCo).
4. Preying behavior with try_number and escape (Eq 4).
5. Swarming behavior with center position and crowd factor check (Eq 5).
6. Following behavior with local best neighbor and crowd factor check (Eq 6).
7. Discrete integer position increment Delta mapping (Eq 13).
8. Adaptive visual (Lorentzian) and step (Gaussian) parameter tuning (Eq 7).
9. Algorithm 2 (RFSA-RST) stopping criteria:
   - Target dependency gamma_C match.
   - Generation average fitness change <= 0.001.
=============================================================================
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Optional, Dict, Any
from rst_core import (
    calculate_dependency,
    find_core_attributes,
    CombinatorialCoder,
    FastRSTEvaluator
)


def lorentzian_function(x: float, x0: float = 0.0, gamma: float = 2.0) -> float:
    """Lorentzian function f(x, x0, gamma) = 1 / (1 + ((x - x0)/gamma)^2)."""
    return 1.0 / (1.0 + ((x - x0) / gamma) ** 2)


def gaussian_function(x: float) -> float:
    """Standard normal distribution shape g(x) = exp(-x^2 / 2)."""
    return float(np.exp(-(x ** 2) / 2.0))


def apply_discrete_step(x_current: int, delta: float, max_comb: int) -> int:
    """
    Equation (13) from Su & Guo (2017):
    X_{i|next} = X_i + round(Delta) + 1   if Delta > 0
                 X_i + round(Delta) - 1   else
    Clamped strictly to valid combination range [1, max_comb].
    """
    if delta > 0:
        step_val = int(np.round(delta)) + 1
    elif delta < 0:
        step_val = int(np.round(delta)) - 1
    else:
        step_val = np.random.choice([-1, 1])

    new_pos = int(np.clip(x_current + step_val, 1, max_comb))
    return new_pos


class ArtificialFish:
    """Represents a single fish individual in the RFSA-RST swarm."""
    def __init__(self, position: int, fitness: float):
        self.position = position
        self.fitness = fitness


class RFSA_RST:
    """
    Restrained Fish Swarm Algorithm based on Rough Set Theory.
    """
    def __init__(
        self,
        df: pd.DataFrame,
        condition_attributes: List[str],
        decision_attribute: str,
        pop_size: int = 15,
        max_iter: int = 20,
        crowd_factor: float = 0.618,
        try_number: int = 5,
        verbose: bool = False
    ):
        self.df = df
        self.cond_attrs = list(condition_attributes)
        self.dec_attr = decision_attribute
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.crowd_factor = crowd_factor  # sigma in paper
        self.try_number = try_number
        self.verbose = verbose

        # Initialize fast evaluator
        self.evaluator = FastRSTEvaluator(df, self.cond_attrs, self.dec_attr)
        self.gamma_c = self.evaluator.gamma_c

        # Precompute Core attributes (Eq 3)
        self.core = find_core_attributes(
            df, self.cond_attrs, self.dec_attr, self.gamma_c, self.evaluator
        )
        self.core_indices = [self.evaluator.attr_to_idx[a] for a in self.core]
        
        # Non-core attributes pool L = C \ Core
        self.L = [a for a in self.cond_attrs if a not in self.core]
        self.L_indices = [self.evaluator.attr_to_idx[a] for a in self.L]
        self.n = len(self.L)

        # Computation counters for explicit profiling/reporting
        self.fitness_calls = 0
        self.hamming_calls = 0
        self.distance_checks = 0

    def fitness(self, pos: int, coder: CombinatorialCoder) -> Tuple[float, List[int]]:
        """Evaluates rough set fitness F(X) = gamma_{h(X) U Core}(D) (Eq 14)."""
        self.fitness_calls += 1
        comb_tuple = coder.decode(pos)
        # comb_tuple is 1-based indexing into non-core list L
        selected_non_core_indices = [self.L_indices[idx - 1] for idx in comb_tuple]
        full_subset_indices = self.core_indices + selected_non_core_indices
        fit = self.evaluator.eval_indices(full_subset_indices)
        return fit, full_subset_indices

    def _eval_comb_pos(self, pos: int, coder: CombinatorialCoder) -> Tuple[float, List[int]]:
        """Compatibility wrapper delegating to fitness()."""
        return self.fitness(pos, coder)

    def hamming_distance(self, pos1: int, pos2: int, coder: CombinatorialCoder) -> int:
        """
        Computes discrete feature-subset Hamming distance between two fish positions:
        d_H(h(pos1), h(pos2)) = |h(pos1) XOR h(pos2)| = 2 * (m - |h(pos1) & h(pos2)|).
        """
        self.hamming_calls += 1
        s1 = set(coder.decode(pos1))
        s2 = set(coder.decode(pos2))
        return len(s1 ^ s2)

    def _prey_behavior(
        self,
        i: int,
        swarm: List[ArtificialFish],
        visual: float,
        step: float,
        max_comb: int,
        coder: CombinatorialCoder
    ) -> int:
        """
        Preying Behavior (Equation 4):
        Randomly select X_j within visual scope. If Y_j > Y_i, move towards X_j.
        Repeat up to try_number. If not improved, make a random move within visual scope.
        """
        current_fish = swarm[i]
        xi = current_fish.position
        yi = current_fish.fitness

        best_cand_pos = None
        best_cand_fit = -1.0

        for _ in range(self.try_number):
            # Select random position within visual scope
            offset = np.random.randint(-int(max(1, visual)), int(max(1, visual)) + 1)
            if offset == 0:
                offset = np.random.choice([-1, 1])
            xj = int(np.clip(xi + offset, 1, max_comb))
            if xj == xi:
                continue

            yj, _ = self.fitness(xj, coder)
            if yj > yi:
                best_cand_pos = xj
                best_cand_fit = yj
                break

        if best_cand_pos is not None:
            # Move towards xj (Eq 4, branch 1)
            dist = abs(best_cand_pos - xi)
            delta = np.random.rand() * step * ((best_cand_pos - xi) / max(1e-9, dist))
        else:
            # Random exploration move (Eq 4, branch 2)
            direction = np.random.choice([-1.0, 1.0])
            delta = np.random.rand() * step * direction

        return apply_discrete_step(xi, delta, max_comb)

    def _swarm_behavior(
        self,
        i: int,
        swarm: List[ArtificialFish],
        visual: float,
        step: float,
        max_comb: int,
        coder: CombinatorialCoder,
        visual_h: Optional[int] = None
    ) -> int:
        """
        Swarming Behavior (Equation 5):
        Find companions in visual scope via Hamming distance, compute center Xc.
        If sigma * Y_i < Y_c / n_f, move towards Xc; else execute preying.
        """
        current_fish = swarm[i]
        xi = current_fish.position
        yi = current_fish.fitness
        if visual_h is None:
            visual_h = max(2, 2 * coder.m)

        # Find neighbors within Hamming visual scope
        neighbors = []
        for f in swarm:
            if f is not current_fish:
                self.distance_checks += 1
                if self.hamming_distance(xi, f.position, coder) <= visual_h:
                    neighbors.append(f)
        nf = len(neighbors)

        if nf == 0:
            return self._prey_behavior(i, swarm, visual, step, max_comb, coder)

        # Corrected Set-Space Centroid: Majority voting over attribute presence
        attr_counts = np.zeros(self.n + 1, dtype=int)
        for f in neighbors:
            for a_idx in coder.decode(f.position):
                attr_counts[a_idx] += 1
        top_attrs = tuple(sorted(np.argsort(-attr_counts[1:])[:coder.m] + 1))
        center_pos = coder.encode(top_attrs)
        yc, _ = self.fitness(center_pos, coder)

        # Corrected Crowding condition (Eq 5): prevents swarm choking when nf >= 2
        if (self.crowd_factor * (nf / len(swarm)) * yi) < yc:
            dist = abs(center_pos - xi)
            if dist > 0:
                delta = np.random.rand() * step * ((center_pos - xi) / dist)
                return apply_discrete_step(xi, delta, max_comb)

        return self._prey_behavior(i, swarm, visual, step, max_comb, coder)

    def _follow_behavior(
        self,
        i: int,
        swarm: List[ArtificialFish],
        visual: float,
        step: float,
        max_comb: int,
        coder: CombinatorialCoder,
        visual_h: Optional[int] = None
    ) -> int:
        """
        Following Behavior (Equation 6):
        Find companion with highest fitness Xmax in Hamming visual scope.
        If sigma * (nf / N) * Y_i < Y_max, move towards Xmax; else execute preying.
        """
        current_fish = swarm[i]
        xi = current_fish.position
        yi = current_fish.fitness
        if visual_h is None:
            visual_h = max(2, 2 * coder.m)

        neighbors = []
        for f in swarm:
            if f is not current_fish:
                self.distance_checks += 1
                if self.hamming_distance(xi, f.position, coder) <= visual_h:
                    neighbors.append(f)
        nf = len(neighbors)

        if nf == 0:
            return self._prey_behavior(i, swarm, visual, step, max_comb, coder)

        best_neighbor = max(neighbors, key=lambda f: f.fitness)
        xmax = best_neighbor.position
        ymax = best_neighbor.fitness

        # Corrected Crowding condition (Eq 6): prevents swarm choking when nf >= 2
        if ymax > yi and ((self.crowd_factor * (nf / len(swarm)) * yi) < ymax):
            dist = abs(xmax - xi)
            if dist > 0:
                delta = np.random.rand() * step * ((xmax - xi) / dist)
                return apply_discrete_step(xi, delta, max_comb)

        return self._prey_behavior(i, swarm, visual, step, max_comb, coder)

    def _build_result(self, reduct: List[str], dependency: float, search_m: int) -> Dict[str, Any]:
        return {
            'reduct': reduct,
            'cardinality': len(reduct),
            'dependency': dependency,
            'core_features': self.core,
            'search_cardinality_m': search_m,
            'fitness_calls': self.fitness_calls,
            'actual_fitness_calls': self.fitness_calls,
            'positive_region_calls': self.evaluator.positive_region_calls,
            'hamming_distance_checks': self.distance_checks,
            'hamming_distance_calls': self.hamming_calls,
        }

    def run(self) -> Dict[str, Any]:
        """
        Executes Algorithm 2: RFSA-RST(DS).
        Returns dictionary containing:
        - 'reduct': selected feature names
        - 'cardinality': number of features
        - 'dependency': final rough set dependency
        - 'core_features': core attributes identified
        - 'search_cardinality_m': combination size where reduct was found
        """
        # Step 1: Check if Core alone provides target dependency
        core_gamma = self.evaluator.eval_indices(self.core_indices)
        if np.isclose(core_gamma, self.gamma_c, atol=1e-5):
            if self.verbose:
                print(f"[RFSA-RST] Core alone satisfies gamma_C: {self.core}")
            return self._build_result(self.core, core_gamma, 0)

        # Step 2: Incremental cardinality search m = 1, 2, ..., n
        for m in range(1, self.n + 1):
            coder = CombinatorialCoder(self.n, m)
            max_comb = coder.total_combinations
            actual_pop = min(self.pop_size, max_comb)

            # Random initial population within {1, ..., C(n, m)}
            init_positions = np.random.choice(range(1, max_comb + 1), size=actual_pop, replace=False)
            swarm = []
            for pos in init_positions:
                fit, subset_idxs = self.fitness(pos, coder)
                swarm.append(ArtificialFish(pos, fit))
                # Check if an initial fish already hit target dependency
                if np.isclose(fit, self.gamma_c, atol=1e-5):
                    reduct = [self.evaluator.cond_attrs[idx] for idx in subset_idxs]
                    if self.verbose:
                        print(f"[RFSA-RST] Minimal reduct found at m={m}: {reduct}")
                    return self._build_result(reduct, fit, m)

            # Adaptive visual and step base parameters
            visual_base = max(2.0, 0.15 * max_comb)
            step_base = max(1.0, 0.05 * max_comb)

            avgo = 0.0

            for gen in range(1, self.max_iter + 1):
                # Adaptive parameter scaling (Eq 7)
                norm_gen = gen / self.max_iter
                lor = lorentzian_function(4.0 * norm_gen, 0.0, 2.0)
                visual = max(1.0, visual_base * lor)
                visual_h = max(2, int(round(2.0 * m * (0.4 + 0.6 * lor))))
                step = max(1.0, step_base * gaussian_function(norm_gen))

                new_positions = []
                for i in range(actual_pop):
                    # Each fish evaluates following and swarming candidate moves
                    pos_follow = self._follow_behavior(i, swarm, visual, step, max_comb, coder, visual_h)
                    pos_swarm = self._swarm_behavior(i, swarm, visual, step, max_comb, coder, visual_h)

                    fit_follow, _ = self.fitness(pos_follow, coder)
                    fit_swarm, _ = self.fitness(pos_swarm, coder)

                    # Choose the move with higher food satisfaction
                    if fit_follow >= fit_swarm:
                        best_pos = pos_follow
                    else:
                        best_pos = pos_swarm

                    new_positions.append(best_pos)

                # Update swarm positions and fitnesses
                fitness_sum = 0.0
                for i in range(actual_pop):
                    new_p = new_positions[i]
                    fit, subset_idxs = self.fitness(new_p, coder)
                    swarm[i].position = new_p
                    swarm[i].fitness = fit

                    # Check for optimal minimal reduct (Algorithm 2)
                    if np.isclose(fit, self.gamma_c, atol=1e-5):
                        reduct = [self.evaluator.cond_attrs[idx] for idx in subset_idxs]
                        if self.verbose:
                            print(f"[RFSA-RST] Minimal reduct found at m={m}, gen={gen}: {reduct}")
                        return self._build_result(reduct, fit, m)

                    fitness_sum += fit

                avgn = fitness_sum / actual_pop
                change = abs(avgn - avgo)
                avgo = avgn

                # Convergence check inside current loop (Algorithm 2)
                if change <= 0.001 and gen > 1:
                    if self.verbose:
                        print(f"[RFSA-RST] Convergence reached at m={m}, gen={gen} (change <= 0.001)")
                    break

        # Fallback if no smaller reduct found
        return self._build_result(self.cond_attrs, self.gamma_c, self.n)


def run_rfsa_rst(
    df: pd.DataFrame,
    cond_attrs: List[str],
    dec_attr: str,
    pop_size: int = 15,
    max_iter: int = 20,
    **kwargs
) -> List[str]:
    """Convenience function returning the attribute reduct list."""
    optimizer = RFSA_RST(
        df, cond_attrs, dec_attr, pop_size=pop_size, max_iter=max_iter, **kwargs
    )
    result = optimizer.run()
    return result['reduct']
