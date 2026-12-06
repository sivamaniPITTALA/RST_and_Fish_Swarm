"""
ga_rst.py
=============================================================================
Implementation of RGA-RST (Restrained Genetic Algorithm based on Rough Set Theory)
according to:
- J. Wroblewski (1995), "Finding minimal reducts using genetic algorithms".
- A. K. Das et al. (2012), "Applying restrained genetic algorithm for attribute
  reduction using attribute dependency and discernibility matrix".
- Su & Guo (2017), Section 5 benchmark comparison (RGA-RST).

Key Features:
1. Core attribute pre-selection.
2. Restrained level-by-level cardinality search (m = 1, 2, ..., n) matching RFSA-RST.
3. Fixed-cardinality combination chromosomes of size m from non-core pool L.
4. Roulette wheel / tournament selection based on rough set dependency.
5. Cardinality-preserving crossover and swap mutation.
6. Target dependency stopping criterion or convergence change <= 0.001.
=============================================================================
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Optional, Dict, Any, Set
from rst_core import (
    calculate_dependency,
    find_core_attributes,
    CombinatorialCoder,
    FastRSTEvaluator
)


class RGA_RST:
    """
    Restrained Genetic Algorithm for Rough Set Minimal Attribute Reduction.
    """
    def __init__(
        self,
        df: pd.DataFrame,
        condition_attributes: List[str],
        decision_attribute: str,
        pop_size: int = 20,
        max_iter: int = 25,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.1,
        tournament_size: int = 3,
        verbose: bool = False
    ):
        self.df = df
        self.cond_attrs = list(condition_attributes)
        self.dec_attr = decision_attribute
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.verbose = verbose

        self.evaluator = FastRSTEvaluator(df, self.cond_attrs, self.dec_attr)
        self.gamma_c = self.evaluator.gamma_c

        # Precompute Core attributes
        self.core = find_core_attributes(
            df, self.cond_attrs, self.dec_attr, self.gamma_c, self.evaluator
        )
        self.core_indices = [self.evaluator.attr_to_idx[a] for a in self.core]

        # Non-core attributes pool L = C \ Core
        self.L = [a for a in self.cond_attrs if a not in self.core]
        self.L_indices = [self.evaluator.attr_to_idx[a] for a in self.L]
        self.n = len(self.L)

    def _eval_individual(self, non_core_subset: List[int]) -> float:
        """Evaluates rough set dependency for non-core subset unioned with Core."""
        full_subset = self.core_indices + non_core_subset
        return self.evaluator.eval_indices(full_subset)

    def _tournament_select(self, population: List[List[int]], fitnesses: List[float]) -> List[int]:
        """Tournament selection."""
        candidates = np.random.choice(len(population), size=min(self.tournament_size, len(population)), replace=False)
        best_idx = max(candidates, key=lambda idx: fitnesses[idx])
        return list(population[best_idx])

    def _crossover(self, parent1: List[int], parent2: List[int], m: int) -> Tuple[List[int], List[int]]:
        """
        Cardinality-preserving crossover:
        Combines attributes from both parents and forms two distinct valid m-subsets.
        """
        if np.random.rand() > self.crossover_rate or parent1 == parent2:
            return list(parent1), list(parent2)

        union_pool = list(set(parent1).union(set(parent2)))
        if len(union_pool) < m:
            return list(parent1), list(parent2)

        # Form child 1
        np.random.shuffle(union_pool)
        child1 = sorted(union_pool[:m])

        # Form child 2
        np.random.shuffle(union_pool)
        child2 = sorted(union_pool[:m])
        return child1, child2

    def _mutate(self, individual: List[int], m: int) -> List[int]:
        """
        Swap mutation:
        With probability mutation_rate, replaces one attribute in the subset with
        an attribute from the unused non-core pool.
        """
        mutated = list(individual)
        if np.random.rand() < self.mutation_rate:
            unused = [idx for idx in self.L_indices if idx not in mutated]
            if unused and len(mutated) > 0:
                replace_pos = np.random.randint(0, len(mutated))
                new_attr = np.random.choice(unused)
                mutated[replace_pos] = new_attr
                mutated = sorted(list(set(mutated)))
                # If set duplicate reduced size, re-add from unused
                while len(mutated) < m and unused:
                    rem = [u for u in unused if u not in mutated]
                    if not rem:
                        break
                    mutated.append(np.random.choice(rem))
                    mutated.sort()
        return mutated

    def run(self) -> Dict[str, Any]:
        """
        Executes RGA-RST.
        Returns minimal reduct, cardinality, and dependency.
        """
        # Step 1: Check Core alone
        core_gamma = self.evaluator.eval_indices(self.core_indices)
        if np.isclose(core_gamma, self.gamma_c, atol=1e-5):
            if self.verbose:
                print(f"[RGA-RST] Core alone satisfies gamma_C: {self.core}")
            return {
                'reduct': self.core,
                'cardinality': len(self.core),
                'dependency': core_gamma,
                'core_features': self.core,
                'search_cardinality_m': 0
            }

        # Step 2: Restrained level-by-level search m = 1, 2, ..., n
        for m in range(1, self.n + 1):
            coder = CombinatorialCoder(self.n, m)
            max_comb = coder.total_combinations
            actual_pop_size = min(self.pop_size, max_comb)

            # Initialize population with distinct m-combinations
            init_indices = np.random.choice(range(1, max_comb + 1), size=actual_pop_size, replace=False)
            population = []
            fitnesses = []

            for code_idx in init_indices:
                comb_tuple = coder.decode(code_idx)
                subset_idxs = [self.L_indices[i - 1] for i in comb_tuple]
                fit = self._eval_individual(subset_idxs)
                population.append(subset_idxs)
                fitnesses.append(fit)

                if np.isclose(fit, self.gamma_c, atol=1e-5):
                    reduct = [self.evaluator.cond_attrs[idx] for idx in (self.core_indices + subset_idxs)]
                    if self.verbose:
                        print(f"[RGA-RST] Minimal reduct found at m={m}: {reduct}")
                    return {
                        'reduct': reduct,
                        'cardinality': len(reduct),
                        'dependency': fit,
                        'core_features': self.core,
                        'search_cardinality_m': m
                    }

            avgo = 0.0

            for gen in range(1, self.max_iter + 1):
                # Elitism: keep best
                best_idx = int(np.argmax(fitnesses))
                new_pop = [list(population[best_idx])]

                while len(new_pop) < actual_pop_size:
                    p1 = self._tournament_select(population, fitnesses)
                    p2 = self._tournament_select(population, fitnesses)
                    c1, c2 = self._crossover(p1, p2, m)
                    c1 = self._mutate(c1, m)
                    c2 = self._mutate(c2, m)
                    new_pop.append(c1)
                    if len(new_pop) < actual_pop_size:
                        new_pop.append(c2)

                population = new_pop
                fitnesses = [self._eval_individual(ind) for ind in population]

                # Check if any individual achieved target dependency
                max_fit_idx = int(np.argmax(fitnesses))
                if np.isclose(fitnesses[max_fit_idx], self.gamma_c, atol=1e-5):
                    reduct = [self.evaluator.cond_attrs[idx] for idx in (self.core_indices + population[max_fit_idx])]
                    if self.verbose:
                        print(f"[RGA-RST] Minimal reduct found at m={m}, gen={gen}: {reduct}")
                    return {
                        'reduct': reduct,
                        'cardinality': len(reduct),
                        'dependency': fitnesses[max_fit_idx],
                        'core_features': self.core,
                        'search_cardinality_m': m
                    }

                avgn = float(np.mean(fitnesses))
                change = abs(avgn - avgo)
                avgo = avgn

                if change <= 0.001 and gen > 1:
                    if self.verbose:
                        print(f"[RGA-RST] Converged at m={m}, gen={gen} (change <= 0.001)")
                    break

        return {
            'reduct': self.cond_attrs,
            'cardinality': len(self.cond_attrs),
            'dependency': self.gamma_c,
            'core_features': self.core,
            'search_cardinality_m': self.n
        }


def run_ga_rst(
    df: pd.DataFrame,
    cond_attrs: List[str],
    dec_attr: str,
    pop_size: int = 20,
    max_iter: int = 25,
    **kwargs
) -> List[str]:
    """Convenience function returning the attribute reduct list."""
    optimizer = RGA_RST(
        df, cond_attrs, dec_attr, pop_size=pop_size, max_iter=max_iter, **kwargs
    )
    result = optimizer.run()
    return result['reduct']
