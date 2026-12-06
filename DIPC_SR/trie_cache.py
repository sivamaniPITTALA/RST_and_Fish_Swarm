"""
trie_cache.py
=============================================================================
Phase 3: Lexicographical Subset Trie (with Rough Set Monotonicity Inheritance)
and Bounded LRU Partition Cache.

Key Mechanisms:
  1. LexicographicalSubsetTrie:
     - Indexes every evaluated canonical attribute subset R = (a_1 < ... < a_m).
     - Exact Subset Hit: recovers scalar (gamma_R, pos_count) in O(|R|) even after
       heavy PartitionState arrays are evicted from the bounded LRU Cache.
     - Upward Saturation Monotonicity: if an evaluated subset A <= R already
       achieved gamma_A >= gamma_C - eps, then R MUST achieve gamma_C; inherits
       immediately with zero row/equivalence partitioning.
     - Downward Zero Monotonicity: if an evaluated superset S >= R had gamma_S = 0,
       then R MUST have gamma_R = 0 (since POS_R(D) subset POS_S(D)).
     - Best Resident Ancestor Discovery: traverses Q-filtered branches of the Trie
       to find the largest subset A < Q currently resident in BoundedLRUPartitionCache
       so Phase 2 can execute boundary-only incremental_refine(A -> Q).
  2. BoundedLRUPartitionCache:
     - OrderedDict LRU managing heavy PartitionState objects under strict
       max_entries AND max_memory_bytes limits.
     - Tracks hits, misses, evictions, and current/peak byte footprint.
=============================================================================
"""

from collections import OrderedDict
from typing import Tuple, Dict, Optional, List
from dataclasses import dataclass

from .baseline_rst import PartitionState


class TrieNode:
    """Compact prefix-tree node storing scalar RST subset summary."""
    __slots__ = ("children", "gamma", "pos_count", "is_saturated")

    def __init__(self) -> None:
        self.children: Dict[int, "TrieNode"] = {}
        self.gamma: Optional[float] = None
        self.pos_count: Optional[int] = None
        self.is_saturated: bool = False


@dataclass
class TrieLookupResult:
    hit_type: Optional[str]   # 'trie_exact' | 'trie_mono_up' | 'trie_mono_down' | None
    gamma: Optional[float]
    pos_count: Optional[int]


def subset_to_bitmask(subset: Tuple[int, ...]) -> int:
    """Encodes sorted attribute tuple into arbitrary-precision Python int bitmask."""
    mask = 0
    for idx in subset:
        mask |= (1 << idx)
    return mask


class BoundedLRUPartitionCache:
    """
    Bounded LRU cache holding heavy PartitionState objects under both entry-count
    and byte-budget caps to prevent RAM exhaustion on large datasets.
    """

    def __init__(self, max_entries: int = 256, max_bytes: int = 16 * 1024 * 1024):
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(4096, int(max_bytes))
        self._cache: OrderedDict[Tuple[int, ...], PartitionState] = OrderedDict()
        self.current_bytes = 0
        self.peak_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.puts = 0

    def __contains__(self, key: Tuple[int, ...]) -> bool:
        return key in self._cache

    def get(self, key: Tuple[int, ...], count_stat: bool = True) -> Optional[PartitionState]:
        state = self._cache.get(key)
        if state is not None:
            self._cache.move_to_end(key, last=True)
            if count_stat:
                self.hits += 1
            return state
        if count_stat:
            self.misses += 1
        return None

    def peek_resident(self, key: Tuple[int, ...]) -> Optional[PartitionState]:
        """Non-mutating membership lookup used when scanning Trie ancestors."""
        return self._cache.get(key)

    def put(self, key: Tuple[int, ...], state: PartitionState) -> None:
        item_bytes = state.nbytes
        if key in self._cache:
            old = self._cache.pop(key)
            self.current_bytes -= old.nbytes
        elif item_bytes > self.max_bytes:
            # Single item exceeds entire cache byte cap; keep minimally without caching
            return

        while (len(self._cache) >= self.max_entries) or (
            self._cache and self.current_bytes + item_bytes > self.max_bytes
        ):
            _, evicted = self._cache.popitem(last=False)
            self.current_bytes -= evicted.nbytes
            self.evictions += 1

        self._cache[key] = state
        self.current_bytes += item_bytes
        if self.current_bytes > self.peak_bytes:
            self.peak_bytes = self.current_bytes
        self.puts += 1

    def __len__(self) -> int:
        return len(self._cache)


class LexicographicalSubsetTrie:
    """
    Lexicographical Trie indexing evaluated attribute subsets with Rough Set
    Monotonicity inheritance (upward target saturation + downward zero pruning)
    and resident ancestor resolution for incremental partition refinement.
    """

    def __init__(self, target_gamma: float, n_objects: int):
        self.root = TrieNode()
        self.target_gamma = target_gamma
        self.n_objects = n_objects
        self.node_count = 1
        self.indexed_subsets = 0

        # Minimal witness bitmasks for O(1)-C-int monotonicity checks
        # saturated_witnesses: masks A where gamma_A >= target_gamma
        self.saturated_witnesses: List[int] = []
        # maximal_zero_witnesses: masks S where gamma_S == 0 (up to 128 latest witnesses)
        self.zero_witnesses: List[int] = []
        self.max_zero_witnesses = 128
        self.max_zero_card = 0

        # Telemetry
        self.exact_hits = 0
        self.mono_up_hits = 0
        self.mono_down_hits = 0

    @property
    def estimated_memory_bytes(self) -> int:
        # Approximate compact memory footprint (~140 bytes per TrieNode w/ dict + slots)
        return self.node_count * 140 + (len(self.saturated_witnesses) + len(self.zero_witnesses)) * 40

    def lookup(self, subset: Tuple[int, ...], check_monotonicity: bool = True) -> TrieLookupResult:
        """
        Checks:
          1. Exact subset path in O(|R|).
          2. Upward saturation monotonicity: any witness A <= R with gamma_A == gamma_C
             guarantees gamma_R == gamma_C.
          3. Downward zero monotonicity: any witness S >= R with gamma_S == 0
             guarantees gamma_R == 0.
        """
        node = self.root
        found_path = True
        for attr in subset:
            nxt = node.children.get(attr)
            if nxt is None:
                found_path = False
                break
            node = nxt

        if found_path and node.gamma is not None:
            self.exact_hits += 1
            return TrieLookupResult("trie_exact", node.gamma, node.pos_count)

        if check_monotonicity and subset:
            check_sat = len(self.saturated_witnesses) > 0
            check_zero = len(self.zero_witnesses) > 0 and len(subset) <= self.max_zero_card
            if check_sat or check_zero:
                q_mask = subset_to_bitmask(subset)
                if check_sat:
                    for a_mask in self.saturated_witnesses:
                        if (q_mask & a_mask) == a_mask:
                            self.mono_up_hits += 1
                            pos_target = int(round(self.target_gamma * self.n_objects))
                            return TrieLookupResult("trie_mono_up", self.target_gamma, pos_target)

                if check_zero:
                    for z_mask in self.zero_witnesses:
                        if (z_mask & q_mask) == q_mask:
                            self.mono_down_hits += 1
                            return TrieLookupResult("trie_mono_down", 0.0, 0)

        return TrieLookupResult(None, None, None)

    def insert(self, subset: Tuple[int, ...], gamma: float, pos_count: int) -> None:
        node = self.root
        for attr in subset:
            nxt = node.children.get(attr)
            if nxt is None:
                nxt = TrieNode()
                node.children[attr] = nxt
                self.node_count += 1
            node = nxt

        is_new = node.gamma is None
        node.gamma = gamma
        node.pos_count = pos_count
        is_sat = gamma >= self.target_gamma - 1e-9
        node.is_saturated = is_sat

        if is_new:
            self.indexed_subsets += 1

        if subset:
            if is_sat:
                mask = subset_to_bitmask(subset)
                # Only keep minimal saturated witnesses (prune supersets)
                covered = any((mask & w) == w for w in self.saturated_witnesses)
                if not covered:
                    self.saturated_witnesses = [
                        w for w in self.saturated_witnesses if (w & mask) != mask
                    ]
                    self.saturated_witnesses.append(mask)
            elif pos_count == 0:
                mask = subset_to_bitmask(subset)
                covered = any((w & mask) == mask for w in self.zero_witnesses)
                if not covered:
                    self.zero_witnesses = [
                        w for w in self.zero_witnesses if (mask & w) != w
                    ]
                    if len(self.zero_witnesses) >= self.max_zero_witnesses:
                        self.zero_witnesses.pop(0)
                    self.zero_witnesses.append(mask)
                    if len(subset) > self.max_zero_card:
                        self.max_zero_card = len(subset)

    def find_best_resident_subset(
        self,
        target_subset: Tuple[int, ...],
        lru_cache: BoundedLRUPartitionCache,
        max_added: int,
    ) -> Optional[PartitionState]:
        """
        Locates the largest subset A < target_subset currently resident in the bounded
        LRU cache with |Q \\ A| <= min(2, max_added), using O(m) 1-drop dict lookups
        and flat O(m^2) 2-drop checks (bounded for m <= 12) instead of deep recursion.
        """
        m = len(target_subset)
        if m <= 1 or len(lru_cache) == 0:
            return None

        # Fast path 1: direct 1-drop subsets (d_anc = 1), strictly O(m)
        for drop_idx in range(m - 1, -1, -1):
            cand = target_subset[:drop_idx] + target_subset[drop_idx + 1 :]
            res = lru_cache.peek_resident(cand)
            if res is not None:
                lru_cache._cache.move_to_end(cand, last=True)
                return res

        # Fast path 2: flat iterative 2-drop check when small subset & worthwhile universe size
        if max_added >= 2 and 3 <= m <= 6 and self.n_objects >= 400:
            for i in range(m - 1, 0, -1):
                prefix_mid = target_subset[:i]
                suffix_tail = target_subset[i + 1 :]
                for j in range(i - 1, -1, -1):
                    cand = prefix_mid[:j] + prefix_mid[j + 1 :] + suffix_tail
                    res = lru_cache.peek_resident(cand)
                    if res is not None:
                        lru_cache._cache.move_to_end(cand, last=True)
                        return res

        return None

