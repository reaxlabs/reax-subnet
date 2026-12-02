"""Public-score comparison shared by the kit and the pinned-board calibration."""
from statistics import fmean


def overall_level(scores, feature_ids, benchmark):
    others = [scores.get(i) for i in feature_ids if i != benchmark]
    if not others or None in others:
        return None
    return fmean(others)


def upper_line(fit, level):
    return fit["intercept"] + fit["slope"] * level + 2.5 * fit["residual_sd"]


def unusually_high(score, sampling_se, line):
    return score - 2 * sampling_se > line
