from math import ceil


def iter_gulps(nspectra, gulp, overlap, tscrunch=1):
    """
    Yield the start, read length and local slice to keep for each gulp.

    All lengths are in input samples. Split the requested overlap equally
    between adjacent gulps, rounding each margin up to a full time bin.
    Only an incomplete bin at the end of the observation is discarded.
    """

    if tscrunch < 1 or gulp % tscrunch:
        raise ValueError("The gulp size must be a multiple of a positive tscrunch.")

    margin = ceil(overlap / (2 * tscrunch)) * tscrunch
    if overlap < 0 or 2 * margin >= gulp:
        raise ValueError(
            "The aligned overlap must be non-negative and smaller than a gulp."
        )

    start = 0
    while start < nspectra:
        count = min(gulp, nspectra - start)
        last = start + count == nspectra
        left = 0 if start == 0 else margin
        right = count - count % tscrunch if last else count - margin
        if right > left:
            yield start, count, slice(left, right)
        if last:
            break
        start += gulp - 2 * margin
