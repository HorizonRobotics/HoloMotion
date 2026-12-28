"""Small-matrix operations shared by dynamics representations."""


def mm3(a, b, *, elementwise=False):
    return (
        (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(-2) if elementwise else a @ b
    )


def mv3(a, b, *, elementwise=False):
    return (
        (a * b.unsqueeze(-2)).sum(-1)
        if elementwise
        else (a @ b.unsqueeze(-1)).squeeze(-1)
    )
