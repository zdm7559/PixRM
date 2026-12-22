"""Preference-accuracy metrics used by the PixRM evaluation scripts.

The inputs are always two equally long sequences:

``h``
    Human preference labels: ``1`` (A is better), ``-1`` (B is better) or
    ``0`` (human tie).
``m``
    Model score differences ``score(A) - score(B)``.

The four metrics are deliberately kept separate because they answer different
questions:

* :func:`calc_accuracy_without_ties` drops human ties and counts a model tie as
  an error on a human non-tie.  OOD results in the README use this metric.
* :func:`calc_accuracy_with_ties` scans an epsilon threshold for model ties and
  returns the best accuracy.  The threshold is chosen on the evaluation set, so
  it is a diagnostic rather than a held-out calibration result.
* :func:`calc_accuracy_with_ties_for_editreward_bench` is the EditReward-Bench variant
  that also returns the selected epsilon.
* :func:`suff_stats` / :func:`calc_acc` are the lower-level helpers.
"""

__all__ = [
    "calc_accuracy_with_ties",
    "calc_accuracy_without_ties",
    "calc_accuracy_with_ties_for_editreward_bench",
]


def suff_stats(h, m, epsilon):
    """Build the five-cell preference confusion table.

    +------------+-----------+-----------+-----------+
    | Notation   |          Model Prediction         |
    |            |     <     |     =     |     >     |
    +------------+-----------+-----------+-----------+
    |  Human   < |     C     |     Tm    |     D     |
    |  Label   = |     Th    |    Thm    |     Th    |
    |          > |     D     |     Tm    |     C     |
    +------------+-----------+-----------+-----------+

    ``C``: consistent on the preference; ``D``: discordant; ``Th``: human tie
    but model does not tie; ``Tm``: model ties but human does not; ``Thm``:
    both tie.  A model prediction counts as a tie when ``|m| <= epsilon``.
    """
    C = D = Th = Tm = Thm = 0

    for hi, mi in zip(h, m):
        if hi == 0 and abs(mi) <= epsilon:
            Thm += 1
        elif hi == 0:
            Th += 1
        elif abs(mi) <= epsilon:
            Tm += 1
        elif hi * mi > 0:
            C += 1
        else:
            D += 1
    return C, D, Th, Tm, Thm


def calc_acc(C, D, Th, Tm, Thm):
    """Accuracy from the five confusion counts (ties count as correct when both tie)."""
    return (C + Thm) / (C + D + Th + Tm + Thm)


def calc_accuracy_with_ties(h, m):
    """Return the best tie-calibrated accuracy over all ``|m|`` thresholds.

    The epsilon scan includes zero and every observed ``|m|``.  Because the
    threshold that maximises accuracy is selected on the same pairs, this value
    is optimistic and should not be read as a held-out calibration metric.
    """
    try:
        C, D, Th, Tm, Thm = suff_stats(h, m, -1)

        sorted_pairs = sorted(zip(h, m), key=lambda x: abs(x[1]))

        acc_star = float("-inf")
        epsilon_star = 0
        epsilon_curr = -1

        current_stat = {"C": C, "D": D, "Th": Th, "Tm": Tm, "Thm": Thm}
        for hi, mi in sorted_pairs:
            # Move the current pair out of the previous threshold bucket.
            if hi == 0 and abs(mi) < epsilon_curr:
                current_stat["Thm"] -= 1
            elif hi == 0:
                current_stat["Th"] -= 1
            elif abs(mi) < epsilon_curr:
                current_stat["Tm"] -= 1
            elif hi * mi > 0:
                current_stat["C"] -= 1
            else:
                current_stat["D"] -= 1

            epsilon_curr = abs(mi)

            # Insert it into the new (larger) threshold bucket.
            if hi == 0 and abs(mi) <= epsilon_curr:
                current_stat["Thm"] += 1
            elif hi == 0:
                current_stat["Th"] += 1
            elif abs(mi) <= epsilon_curr:
                current_stat["Tm"] += 1
            elif hi * mi > 0:
                current_stat["C"] += 1
            else:
                current_stat["D"] += 1

            acc_curr = calc_acc(**current_stat)
            if acc_curr > acc_star:
                acc_star = acc_curr
                epsilon_star = epsilon_curr
        return acc_star
    except Exception as e:
        print("Error in tie_calibration:", e)
        return 0


def calc_accuracy_without_ties(h, m):
    """Return pairwise accuracy on human non-ties, excluding model-tie tolerance.

    Human ties are removed from the denominator.  A model tie is counted as an
    incorrect prediction on a human non-tie (``epsilon = -1``, so no model
    prediction is treated as a tie).  This is the default OOD metric.
    """
    C, D, Th, Tm, Thm = suff_stats(h, m, -1)
    return C / (C + D + Tm)


def calc_accuracy_with_ties_for_editreward_bench(h, m):
    """Return ``(max_accuracy, optimal_epsilon)`` for EditReward-Bench ranking.

    Enumerates zero plus every observed absolute score difference and keeps the
    threshold with the highest tie-aware accuracy.  The returned epsilon is
    therefore an in-set diagnostic threshold, not a held-out calibration.
    """
    try:
        if not h:
            return 0.0, 0.0
        unique_diffs = sorted(list(set([abs(s) for s in m])))
        thresholds = [0.0] + unique_diffs
        best_acc = -1.0
        best_epsilon = -1.0
        for epsilon in thresholds:
            C, D, Th, Tm, Thm = suff_stats(h, m, epsilon)
            acc = calc_acc(C, D, Th, Tm, Thm)
            if acc > best_acc:
                best_acc = acc
                best_epsilon = epsilon
        return best_acc, best_epsilon
    except Exception as e:
        print(f"Error in calc_accuracy_with_ties: {e}")
        return 0.0, 0.0


if __name__ == "__main__":
    h = [1, -1, 0, 1, -1, 0, 1, -1, 0]

    scores_A = [0.9, -0.7, 0.1, 0.8, -0.6, 0.2, 0.7, -0.5, 0.3]
    scores_B = [0.1, -0.8, 0.5, 0.5, -0.3, 0.3, 0.4, -0.4, 0.4]
    m = [a - b for a, b in zip(scores_A, scores_B)]

    print("Accuracy with ties:", calc_accuracy_with_ties(h, m))
    print("Accuracy without ties:", calc_accuracy_without_ties(h, m))
