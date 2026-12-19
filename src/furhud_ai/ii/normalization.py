"""Finite dense submatrices only. Padding is not an event."""


def canonical(scores, cycles):
    if type(cycles) is not int or cycles < 0:
        raise ValueError("use a nonnegative cycle count")
    if not cycles:
        return scores.softmax(-1)
    # log_softmax = subtract logsumexp. The final operation normalizes columns.
    z = scores
    for _ in range(cycles):
        z = z.log_softmax(-1).transpose(-1, -2).log_softmax(-1).transpose(-1, -2)
    return z.exp()
