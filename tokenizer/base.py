from collections import Counter, defaultdict
import heapq
from tqdm import tqdm


def get_stats(word_freqs: dict[tuple[int, ...], int]) -> dict[tuple[int, int], int]:
    """Count weighted frequencies of all adjacent token pairs across unique words."""
    counts: dict[tuple[int, int], int] = defaultdict(int)
    for tokens, freq in word_freqs.items():
        for pair in zip(tokens, tokens[1:]):
            counts[pair] += freq
    return dict(counts)


def merge_pair(
    word_freqs: dict[tuple[int, ...], int],
    pair: tuple[int, int],
    new_id: int,
) -> dict[tuple[int, ...], int]:
    """Replace all non-overlapping occurrences of `pair` with `new_id`."""
    new_word_freqs: dict[tuple[int, ...], int] = {}
    p0, p1 = pair

    for tokens, freq in word_freqs.items():
        merged: list[int] = []
        i = 0
        n = len(tokens)
        while i < n:
            if i < n - 1 and tokens[i] == p0 and tokens[i + 1] == p1:
                merged.append(new_id)
                i += 2
            else:
                merged.append(tokens[i])
                i += 1
        new_word_freqs[tuple(merged)] = freq

    return new_word_freqs


def _merge_single_word(tokens: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Helper to merge `pair` -> `new_id` inside one token list."""
    merged: list[int] = []
    p0, p1 = pair
    i = 0
    n = len(tokens)
    while i < n:
        if i < n - 1 and tokens[i] == p0 and tokens[i + 1] == p1:
            merged.append(new_id)
            i += 2
        else:
            merged.append(tokens[i])
            i += 1
    return merged


def train_bpe_fast(
    word_freqs: dict[tuple[int, ...], int],
    num_merges: int,
    start_id: int = 256,
) -> dict[tuple[int, int], int]:
    """Train BPE merges using an inverted index and lazy max-heap."""
    words: list[list[int]] = [list(tokens) for tokens in word_freqs.keys()]
    freqs: list[int] = list(word_freqs.values())

    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)

    # 1. Build initial pair counts and inverted index
    for w_id, (tokens, freq) in enumerate(zip(words, freqs)):
        if len(tokens) < 2:
            continue
        for pair in zip(tokens, tokens[1:]):
            pair_counts[pair] += freq
            pair_to_words[pair].add(w_id)

    # 2. Build max-heap (negated counts for Python's min-heap)
    heap: list[tuple[int, tuple[int, int]]] = [
        (-count, pair) for pair, count in pair_counts.items() if count > 0
    ]
    heapq.heapify(heap)

    merges: dict[tuple[int, int], int] = {}

    for step in tqdm(range(num_merges), desc="Learning BPE merges"):
        # Pop until we find a valid, non-stale top pair
        best_pair: tuple[int, int] | None = None
        while heap:
            neg_count, candidate = heapq.heappop(heap)
            current_count = pair_counts.get(candidate, 0)
            if current_count > 0 and -neg_count == current_count:
                best_pair = candidate
                break

        if best_pair is None:
            break

        new_id = start_id + step
        merges[best_pair] = new_id

        # Snapshot affected word IDs before mutating the inverted index
        affected_w_ids = list(pair_to_words.pop(best_pair, ()))
        pair_counts.pop(best_pair, None)

        changed_pairs: set[tuple[int, int]] = set()

        for w_id in affected_w_ids:
            old_tokens = words[w_id]
            freq = freqs[w_id]

            # Subtract old pair counts for this word
            old_pair_multiset = Counter(zip(old_tokens, old_tokens[1:]))
            for p, occ in old_pair_multiset.items():
                if p != best_pair:
                    pair_counts[p] -= freq * occ
                    if pair_counts[p] <= 0:
                        pair_counts.pop(p, None)
                    changed_pairs.add(p)
                pair_to_words[p].discard(w_id)

            # Apply merge to this word
            new_tokens = _merge_single_word(old_tokens, best_pair, new_id)
            words[w_id] = new_tokens

            # Add new pair counts for this word
            if len(new_tokens) >= 2:
                new_pair_multiset = Counter(zip(new_tokens, new_tokens[1:]))
                for p, occ in new_pair_multiset.items():
                    pair_counts[p] += freq * occ
                    pair_to_words[p].add(w_id)
                    changed_pairs.add(p)

        # Push updated pair frequencies onto the lazy heap
        for p in changed_pairs:
            cnt = pair_counts.get(p, 0)
            if cnt > 0:
                heapq.heappush(heap, (-cnt, p))

        # Periodic heap compaction to keep memory bounded
        if len(heap) > 4 * max(1, len(pair_counts)):
            heap = [(-cnt, p) for p, cnt in pair_counts.items() if cnt > 0]
            heapq.heapify(heap)

    return merges


if __name__ == "__main__":
    # Parity test: verify train_bpe_fast produces identical merges to naive loop
    sample = {(1, 1, 1): 10, (1, 2, 1, 2): 5, (2, 1, 2): 8}

    # Naive reference
    naive_wf = dict(sample)
    naive_merges = {}
    for step in range(3):
        stats = get_stats(naive_wf)
        if not stats:
            break
        top_pair = max(stats.items(), key=lambda x: (x[1], -x[0][0], -x[0][1]))[0]
        naive_merges[top_pair] = 256 + step
        naive_wf = merge_pair(naive_wf, top_pair, 256 + step)

    fast_merges = train_bpe_fast(sample, num_merges=3, start_id=256)
    print("Naive merges:", naive_merges)
    print("Fast merges: ", fast_merges)
    assert naive_merges == fast_merges, "Mismatch between naive and fast BPE!"
    print("Parity check PASSED!")