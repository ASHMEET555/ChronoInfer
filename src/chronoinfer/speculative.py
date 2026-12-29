from __future__ import annotations


def propose_ngram_draft(history: list[int], max_draft: int, ngram_size: int = 4) -> list[int]:
    """Find the most recent occurrence of the trailing n-gram in request history.

    Returns up to `max_draft` continuation token IDs, or [] if no match is found.
    Strictly replay-local and request-local (uses only tokens already seen by this request).
    """
    if max_draft <= 0 or ngram_size <= 0 or len(history) < ngram_size + 1:
        return []
    needle = history[-ngram_size:]
    limit = len(history) - ngram_size
    last_tok = needle[-1]
    for i in range(limit - 1, -1, -1):
        if history[i + ngram_size - 1] == last_tok and history[i : i + ngram_size] == needle:
            return history[i + ngram_size : i + ngram_size + max_draft]
    return []
