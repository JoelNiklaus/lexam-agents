"""Original score parser and summary. Only numeric grades are distributed."""

import re

import pandas as pd

#: Raised by the confined OpenCode agent when the provider still cut the stream after
#: every resume. Harbor then skips the verifier; the attempt gave no answer and scores 0.
UNGRADED_ZERO_EXCEPTION = "ModelStreamCutError"

#: A number in double brackets, the form the judge prompt asks for ("The correctness
#: score: [[0.5]]"). The prompt asks for steps of 0.1, but the judge also writes
#: two decimals ([[0.65]], [[0.30]]) and means them.
_BRACKETED_NUMBER = re.compile(r"\[\[\s*(\d+(?:\.\d+)?)\s*\]\]")


def judge_score(judgment: str) -> float | None:
    """Return the score a judge response gives, or None when it gives none.

    The score is the last bracketed number in [0, 1]. A judgment that quotes the
    prompt's example ``[[0.5]]`` or drafts a score while reasoning states its final
    score last. A bracketed number outside [0, 1] is not a score on the prompt's
    scale and is skipped. A judgment without any score (cut off mid-sentence, or
    with the score written without brackets) is a failed grading, not a zero.
    """
    scores = [float(s) for s in _BRACKETED_NUMBER.findall(judgment) if 0.0 <= float(s) <= 1.0]
    return scores[-1] if scores else None


def reparse_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Return per run how the re-read judge scores changed the stored ones.

    ``gradings`` counts the stored judge gradings, ``rescored`` those whose score
    now reads differently, ``unscored`` those without any score, and ``change`` the
    run mean minus the mean of the stored rewards, in points.
    """
    grouped = frame.groupby("run", sort=False)
    return pd.DataFrame(
        {
            "gradings": grouped.judge_gradings.apply(lambda g: sum(len(x) for x in g)),
            "rescored": grouped.rescored_gradings.sum(),
            "unscored": grouped.unscored_gradings.sum(),
            "stored_mean": 100 * grouped.stored_reward.mean(),
            "mean": 100 * grouped.reward.mean(),
        }
    ).assign(change=lambda s: s["mean"] - s["stored_mean"])
