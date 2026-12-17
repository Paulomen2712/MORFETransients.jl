"""vocabulary.py: the terms the figures show, in one place. thin.render passes every string of a figure through `polish`, so that each
quantity has one name on the whole site, whatever the data files call it."""
import re

N = "one|two|three|four|five|eight|sixteen"
TERMS = [(re.compile(a), b) for a, b in [
    (r"The running error is taken over ", "The error panel uses a moving window of "), (r"^running error \(", "relative error, moving window ("), (r", running over ", ", moving window of "),
    (r"full model's own(?: step)? error|full model, against half its step|full model, half-step difference", "full model's time-step error"),
    (r"own error of the extrapolated reference", "estimated error of the extrapolated reference"),
    (rf"^((?:reduced model|load projected).*), ({N}) load(s?)$", r"\1, \2 load\3 per term"),
    (rf"(static condensation(?:, |\n))({N}) pair(s?)\b", r"\1\2 mode pair\3"), (rf"((?:reduced model|load projected)(?:, joint order \d)?), ({N}) pair(s?)\b", r"\1, \2 master pair\3"),
    (r"grew without bound and are left out", "diverged and are excluded"), (r"eight draws in ten", "10th to 90th percentile of the draws"),
    (r"The band leaves out the lowest and the highest tenth of the draws\. Its steps are where single draws end\.", "Band: 10th to 90th percentile of the draws, with a step where a draw ends."),
    (r"^change of the frequency", "frequency change"), (r"^sensor (0\.\d+) L$", r"sensor at \1 L"), (r"^torque summed in time", "time integral of the torque"), (r"^sum of torque", "integral of torque"),
    (r"^all sixteen, one period$", "all sixteen records, one period"), (r"^computed, ", "without sampling, "), (r"^one sense$", "first direction"), (r"^other sense$", "opposite direction"),
    (r"Times from half a master period on inside two standard errors: mean shift ([\d.]+ %), variance ([\d.]+ %)", r"After the first half master period the result lies within two standard errors \1 of the time (mean shift) and \2 (variance)"),
    (r"change of the ground spring", "change of the ground stiffness"), (r"^mass (\d), displacement$", r"displacement of mass \1"), (r"^sensor at (0\.\d+) L, velocity", r"velocity at \1 L"),
    (r"^load \(g\)$", "ground acceleration (g)"), (r"^error / largest displacement$", "error / largest displacement of the full model"),
    (r"^zoom at the largest displacement$", "largest displacement"), (r"^zoom on a late peak$", "late peak"), (r"^full model sampled$", "against the full model"), (r"^reduced model sampled$", "against the reduced model"),
    (r"Loop, one sense: ", "Loop, first direction: "), (r"loop, other sense: ", "opposite direction: ")]]


def polish(v):
    """every string in a figure's data, names used as keys included; packed arrays are left alone"""
    if isinstance(v, dict): return {polish(k): polish(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [polish(x) for x in v]
    if not isinstance(v, str) or len(v) > 600: return v
    for a, b in TERMS: v = a.sub(b, v)
    return v
