"""Evaluation coverage is independent of physical policy-failure labels."""


def step_done(
    terminated, timeout, *, evaluation, continue_after_failure=False
):
    if evaluation and continue_after_failure:
        return timeout
    return terminated | timeout
