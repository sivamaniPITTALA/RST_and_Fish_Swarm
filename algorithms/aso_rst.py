"""
aso_rst.py
=============================================================================
Implementation of ASO-RST / ACO-RST (Ant Swarm / Colony Optimization for
Rough Set Attribute Reduction) according to:
- Y. Chen, D. Miao, and R. Wang (2010), "A rough set approach to feature selection
  based on ant colony optimization", Pattern Recognition Letters, 31(3): 226-233.
- R. Forsati et al. (2014), "Enriched ant colony optimization and its application
  in feature selection", Neurocomputing, 142: 354-371.
- Su & Guo (2017), references [19] & [20].

Key Features:
1. Core attribute pre-selection.
2. Pheromone trails tau_a on non-core condition attributes.
3. Heuristic desirability eta_a based on marginal rough set dependency gain:
      eta_a = max(eps, gamma_{R U {a}}(D) - gamma_R(D))
4. Probabilistic transition rule balancing pheromone memory and dependency gain:
      P(a) = [tau_a]^alpha * [eta_a]^beta / sum([tau_u]^alpha * [eta_u]^beta)
5. Pheromone evaporation (rho) and inverse-cardinality pheromone deposit (Q / |R|).
6. Backward pruning of candidate reducts to enforce minimality.
=============================================================================
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Optional, Dict, Any, Set
from rst_core import (
    calculate_dependency,
    find_core_attributes,
    FastRSTEvaluator
)


class ASO_RST:
    """
    Ant Swarm Optimization / Ant Colony Optimization for Rough Set Feature Selection.
    """
    def __init__(
        self,
        df: pd.DataFrame,
        condition_attributes: List[str],
        decision_attribute: str,
        num_ants: int = 20,
        max_iter: int = 30,
        alpha: float = 1.0,     # Pheromone importance
        beta: float = 2.0,      # Heuristic desirability importance
        rho: float = 0.1,       # Evaporation rate
        q0: float = 1.0,        # Pheromone deposit factor
        verbose: bool = False
    ):
        self.df = df
        self.cond_attrs = list(condition_attributes)
        self.dec_attr = decision_attribute
        self.num_ants = num_ants
        self.max_iter = max_iter
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.q0 = q0
        self.verbose = verbose

        self.evaluator = FastRSTEvaluator(df, self.cond_attrs, self.dec_attr)
        self.gamma_c = self.evaluator.gamma_c
        self.D = self.evaluator.n_features

        # Core attributes
        self.core = find_core_attributes(
            df, self.cond_attrs, self.dec_attr, self.gamma_c, self.evaluator
        )
        self.core_indices = [self.evaluator.attr_to_idx[a] for a in self.core]

        # Non-core pool L = C \ Core
        self.L = [a for a in self.cond_attrs if a not in self.core]
        self.L_indices = [self.evaluator.attr_to_idx[a] for a in self.L]
        self.n = len(self.L)

        # Initialize pheromone trails on all condition attributes
        self.pheromone = np.ones(self.D, dtype=np.float64)

    def _prune_reduct(self, subset_indices: List[int]) -> List[int]:
        """Backward pruning: removes non-core attributes that do not affect dependency."""
        current = list(subset_indices)
        for attr_idx in list(current):
            if attr_idx in self.core_indices:
                continue  # Never remove core attributes
            test_subset = [idx for idx in current if idx != attr_idx]
            if len(test_subset) > 0 and np.isclose(self.evaluator.eval_indices(test_subset), self.gamma_c, atol=1e-5):
                current = test_subset
        return current

    def run(self) -> Dict[str, Any]:
        """
        Executes ASO-RST.
        Returns the minimal attribute reduct found.
        """
        # Step 1: Check Core alone
        core_gamma = self.evaluator.eval_indices(self.core_indices)
        if np.isclose(core_gamma, self.gamma_c, atol=1e-5):
            if self.verbose:
                print(f"[ASO-RST] Core alone satisfies gamma_C: {self.core}")
            return {
                'reduct': self.core,
                'cardinality': len(self.core),
                'dependency': core_gamma,
                'core_features': self.core
            }

        best_reduct_indices = list(range(self.D))
        best_cardinality = self.D
        best_dependency = self.gamma_c

        for t in range(1, self.max_iter + 1):
            ants_solutions = []

            for ant in range(self.num_ants):
                # Start with Core attributes
                current_reduct = list(self.core_indices)
                current_gamma = self.evaluator.eval_indices(current_reduct)

                # Available non-core candidate attributes
                candidates = [idx for idx in self.L_indices if idx not in current_reduct]

                while candidates and not np.isclose(current_gamma, self.gamma_c, atol=1e-5):
                    # Compute probabilities for all candidates
                    probs = []
                    gains = []

                    for c in candidates:
                        test_set = current_reduct + [c]
                        gamma_new = self.evaluator.eval_indices(test_set)
                        gain = max(1e-4, gamma_new - current_gamma)
                        gains.append(gain)

                        tau = self.pheromone[c] ** self.alpha
                        eta = gain ** self.beta
                        probs.append(tau * eta)

                    probs = np.array(probs, dtype=np.float64)
                    prob_sum = probs.sum()
                    if prob_sum <= 0 or np.isnan(prob_sum):
                        probs = np.ones(len(candidates)) / len(candidates)
                    else:
                        probs = probs / prob_sum

                    # Select candidate attribute probabilistically
                    selected_candidate = np.random.choice(candidates, p=probs)
                    current_reduct.append(selected_candidate)
                    current_gamma = self.evaluator.eval_indices(current_reduct)
                    candidates.remove(selected_candidate)

                # If full dependency was achieved, prune redundant attributes
                if np.isclose(current_gamma, self.gamma_c, atol=1e-5):
                    pruned_reduct = self._prune_reduct(current_reduct)
                    ants_solutions.append(pruned_reduct)

                    if len(pruned_reduct) < best_cardinality:
                        best_reduct_indices = pruned_reduct
                        best_cardinality = len(pruned_reduct)
                        best_dependency = current_gamma
                        if self.verbose:
                            print(f"[ASO-RST] Ant {ant} found smaller reduct of size {best_cardinality} at gen {t}")

            # Evaporate pheromone
            self.pheromone = (1.0 - self.rho) * self.pheromone

            # Deposit pheromone by ants that found valid reducts
            for sol in ants_solutions:
                # Shorter reducts deposit more pheromone
                deposit_amount = self.q0 / max(1, len(sol))
                for attr_idx in sol:
                    self.pheromone[attr_idx] += deposit_amount

            # Keep pheromone bounded
            self.pheromone = np.clip(self.pheromone, 0.01, 100.0)

            # Early stopping if minimal possible size reached
            if best_cardinality <= len(self.core) + 1 and t > 10:
                break

        reduct_names = [self.evaluator.cond_attrs[idx] for idx in best_reduct_indices]
        return {
            'reduct': reduct_names,
            'cardinality': len(reduct_names),
            'dependency': best_dependency,
            'core_features': self.core
        }


def run_aso_rst(
    df: pd.DataFrame,
    cond_attrs: List[str],
    dec_attr: str,
    num_ants: int = 20,
    max_iter: int = 30,
    **kwargs
) -> List[str]:
    """Convenience function returning the attribute reduct list."""
    optimizer = ASO_RST(
        df, cond_attrs, dec_attr, num_ants=num_ants, max_iter=max_iter, **kwargs
    )
    result = optimizer.run()
    return result['reduct']


# ACO alias
run_aco_rst = run_aso_rst
