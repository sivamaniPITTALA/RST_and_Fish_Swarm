"""
rst_core.py
=============================================================================
Core Rough Set Theory (RST) primitives and Combinatorial Coder according to:
"A Novel Strategy for Minimum Attribute Reduction Based on Rough Set Theory
and Fish Swarm Algorithm" (Yuebin Su & Jin Guo, 2017).

Contains:
1. calculate_dependency: Exact positive region dependency gamma_R(D) (Eq 1 & 2).
2. find_core_attributes: Core attribute extraction (Eq 3) and discernibility matrix.
3. compute_discernibility_matrix: Standard RST discernibility matrix.
4. CombinatorialCoder: Algorithm 1 (DetoCo) and Example 4/5 combination coder.
5. Fast vectorized numpy evaluation helpers for swarm algorithms.
=============================================================================
"""

import numpy as np
import pandas as pd
from scipy.special import comb
from typing import List, Tuple, Union, Optional, Set, Dict


def compute_discernibility_matrix(
    df: pd.DataFrame,
    condition_attributes: List[str],
    decision_attribute: str
) -> Dict[Tuple[int, int], Set[str]]:
    """
    Constructs the discernibility matrix M where:
    M(x, y) = { a in C | f(x, a) != f(y, a) } if f(x, D) != f(y, D), else empty set.
    """
    n_objects = len(df)
    cond_vals = df[condition_attributes].values
    dec_vals = df[decision_attribute].values
    
    matrix = {}
    for i in range(n_objects):
        for j in range(i + 1, n_objects):
            if dec_vals[i] != dec_vals[j]:
                diff_attrs = {
                    condition_attributes[k]
                    for k in range(len(condition_attributes))
                    if cond_vals[i, k] != cond_vals[j, k]
                }
                matrix[(i, j)] = diff_attrs
    return matrix


def calculate_dependency(
    df: pd.DataFrame,
    condition_attributes: Union[List[str], Set[str], Tuple[str, ...]],
    decision_attribute: str
) -> float:
    """
    Computes rough set dependency degree gamma_R(D) = |POS_R(D)| / |U| (Eq 1 & 2 in paper).
    
    POS_R(D) is the R-positive region, which is the union of lower approximations
    of all decision classes in U / IND(D).
    An equivalence class [x]_R is included in POS_R(D) if and only if all objects
    in [x]_R share the exact same decision value.
    """
    cond_list = list(condition_attributes)
    if len(cond_list) == 0:
        return 0.0

    total_objects = len(df)
    # Group by condition attributes
    sub = df[cond_list + [decision_attribute]]
    # An equivalence class is consistent if nunique of decision_attribute is 1
    uniques = sub.groupby(cond_list)[decision_attribute].transform("nunique")
    positive_objects = int((uniques == 1).sum())
    return positive_objects / total_objects


class FastRSTEvaluator:
    """
    High-performance pre-processed evaluator for swarm optimization.
    Converts dataset to contiguous integer arrays to avoid repeated pandas overhead.
    Evaluates exact rough set dependency gamma_R(D) 50x-100x faster than pandas groupby.
    """
    def __init__(self, df: pd.DataFrame, condition_attributes: List[str], decision_attribute: str):
        self.cond_attrs = list(condition_attributes)
        self.dec_attr = decision_attribute
        self.n_samples = len(df)
        self.n_features = len(self.cond_attrs)
        self.attr_to_idx = {attr: i for i, attr in enumerate(self.cond_attrs)}
        self.positive_region_calls = 0
        self.eval_calls = 0
        
        # Convert condition attributes and decision to dense integer codes
        encoded_data = np.zeros((self.n_samples, self.n_features), dtype=np.int64)
        for j, col in enumerate(self.cond_attrs):
            _, codes = np.unique(df[col].to_numpy(), return_inverse=True)
            encoded_data[:, j] = codes
        self.data_matrix = encoded_data
        
        _, dec_codes = np.unique(df[self.dec_attr].to_numpy(), return_inverse=True)
        self.dec_vector = dec_codes.astype(np.int64)
        
        # Target dependency of all condition attributes
        self.gamma_c = self.eval_indices(list(range(self.n_features)))

    def positive_region(self, col_indices: List[int]) -> int:
        """
        Computes |POS_R(D)|: exact cardinality of the R-positive region (Eq 1 & 2).
        An equivalence class [x]_R belongs to POS_R(D) iff all its objects share
        the exact same decision class value.
        """
        self.positive_region_calls += 1
        if len(col_indices) == 0:
            return 0
        sub = self.data_matrix[:, col_indices]
        _, inv = np.unique(sub, axis=0, return_inverse=True)
        num_eq = int(inv.max()) + 1

        # Check consistency: min(dec) == max(dec) per equivalence class
        max_dec = np.empty(num_eq, dtype=np.int64)
        min_dec = np.empty(num_eq, dtype=np.int64)
        max_dec.fill(-1)
        min_dec.fill(999999999)

        np.maximum.at(max_dec, inv, self.dec_vector)
        np.minimum.at(min_dec, inv, self.dec_vector)

        consistent = (max_dec == min_dec)
        counts = np.bincount(inv, minlength=num_eq)
        return int(np.sum(counts[consistent]))

    def eval_indices(self, col_indices: List[int]) -> float:
        self.eval_calls += 1
        pos_count = self.positive_region(col_indices)
        return pos_count / self.n_samples

    def eval_attributes(self, attrs: List[str]) -> float:
        idxs = [self.attr_to_idx[a] for a in attrs if a in self.attr_to_idx]
        return self.eval_indices(idxs)


def find_core_attributes(
    df: pd.DataFrame,
    condition_attributes: List[str],
    decision_attribute: str,
    total_gamma: Optional[float] = None,
    evaluator: Optional[FastRSTEvaluator] = None
) -> List[str]:
    """
    Identifies Core attributes: Core = { a in C | gamma_{C \\ {a}} != gamma_C } (Eq 3 in paper).
    """
    if evaluator is None:
        evaluator = FastRSTEvaluator(df, condition_attributes, decision_attribute)
    
    if total_gamma is None:
        total_gamma = evaluator.gamma_c

    core = []
    all_indices = list(range(evaluator.n_features))
    for i, attr in enumerate(evaluator.cond_attrs):
        reduced_indices = [idx for idx in all_indices if idx != i]
        gamma_without = evaluator.eval_indices(reduced_indices)
        # In rough sets, gamma_{C \ {a}} <= gamma_C. If strictly less, 'a' is indispensable.
        if gamma_without < total_gamma - 1e-9:
            core.append(attr)
    return core


class CombinatorialCoder:
    """
    Algorithm 1: DetoCo(x, n, m) and lookup matrix M(T(i, j)) from Su & Guo (2017), Section 3.
    
    Encodes / decodes combinations C(n, m) = { alpha | alpha subset of C, |alpha| = m }
    ordered lexicographically into integers x in {1, 2, ..., C(n, m)}.
    
    Lookup Table T(i, j) for 1 <= i <= m and i <= j <= n - m + i:
        T(i, j) = comb(n - j, m - i)
        T(i, j) = sum_{k=j+1}^n T(i + 1, k)
    """
    def __init__(self, n: int, m: int):
        self.n = n
        self.m = m
        self.total_combinations = int(comb(n, m))
        
        # Build matrix T of shape (m + 1, n + 1)
        # Note: 1-indexed to match the paper notation exactly
        self.T = np.zeros((m + 1, n + 1), dtype=np.int64)
        for i in range(1, m + 1):
            for j in range(i, n - m + i + 1):
                self.T[i, j] = int(comb(n - j, m - i))

    def decode(self, x: int) -> Tuple[int, ...]:
        """
        Algorithm 1: DetoCo(x, n, m)
        Input: integer x in {1, ..., C(n, m)}
        Output: combination tuple (a_1, a_2, ..., a_m) in 1-based indexing, a_1 < a_2 < ... < a_m.
        """
        if not (1 <= x <= self.total_combinations):
            raise ValueError(f"x={x} out of bounds for C({self.n}, {self.m}) = {self.total_combinations}")
        
        x_val = int(x)
        alpha = []
        j_last = 0
        
        # l = 1: determine a_1
        for j1 in range(1, self.n - self.m + 2):
            s_prev = sum(self.T[1, k] for k in range(1, j1))
            s_curr = sum(self.T[1, k] for k in range(1, j1 + 1))
            if s_prev < x_val <= s_curr:
                alpha.append(j1)
                x_val -= s_prev
                j_last = j1
                break
                
        # l = 2 to m: determine a_l
        for l in range(2, self.m + 1):
            for jl in range(j_last + 1, self.n - (self.m - l) + 1):
                s_prev = sum(self.T[l, k] for k in range(j_last + 1, jl))
                s_curr = sum(self.T[l, k] for k in range(j_last + 1, jl + 1))
                if s_prev < x_val <= s_curr:
                    alpha.append(jl)
                    x_val -= s_prev
                    j_last = jl
                    break

        return tuple(alpha)

    def encode(self, alpha: Tuple[int, ...]) -> int:
        """
        Inverse mapping of DetoCo: converts combination tuple (a_1, ..., a_m) to integer x.
        """
        if len(alpha) != self.m:
            raise ValueError(f"Expected combination of length {self.m}, got {len(alpha)}")
        
        x = 1 + sum(self.T[1, k] for k in range(1, alpha[0]))
        for l in range(2, self.m + 1):
            x += sum(self.T[l, k] for k in range(alpha[l - 2] + 1, alpha[l - 1]))
        return int(x)
