"""Feature construction and inference shared by training and deployment."""
import numpy as np
import pandas as pd

CLASSES = ["F1 Win", "F2 Win", "Draw"]   # encoded as 0, 1, 2

# name in features -> column in the fighter table
DIRECT_DIFFS = {
    "weight_diff_lbs": "natural_lbs", "reach_diff_cm": "reach_cm",
    "height_diff_cm": "height_cm", "age_diff": "age",
    "layoff_diff": "layoff_days", "form_diff": "form",
    **{f"{c}_diff": c for c in (
        "slpm", "sapm", "str_acc", "str_def", "td15", "td_acc", "td_def",
        "kd15", "kd_abs15", "sub15", "ctrl_share", "ctrl_abs_share",
        "win_rate")},
    # Advanced history (opponent strength, adjusted stats, damage, style)
    **{f"{c}_diff": c for c in (
        "elo", "schedule_elo", "adj_str_off", "adj_str_def", "adj_td_off",
        "adj_td_def", "ko_losses", "sub_losses", "recent_losses",
        "recent_ko_loss", "finish_rate", "age_over35", "head_taken",
        "head_abs_pm", "head_share", "leg_share", "distance_share",
        "ground_share")},
}
DIFF_FEATURES = list(DIRECT_DIFFS) + [
    "experience_log_ratio", "southpaw_diff", "switch_diff",
    "strike_matchup", "takedown_matchup", "submission_matchup",
    "striker_vs_grappler",
]
SYM_FEATURES = ["open_stance", "min_experience", "avg_weight_lbs"]
FEATURES = DIFF_FEATURES + SYM_FEATURES


def build_pair_features(a, b):
    """Vectorised features for fighter rows `a` (F1) versus `b` (F2)."""
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    X = pd.DataFrame(index=a.index)
    for feature, column in DIRECT_DIFFS.items():
        X[feature] = a[column].astype(float) - b[column].astype(float)

    X["experience_log_ratio"] = (np.log1p(a["n_fights"])
                                 - np.log1p(b["n_fights"]))
    south_a, south_b = a["stance"] == "Southpaw", b["stance"] == "Southpaw"
    X["southpaw_diff"] = south_a.astype(float) - south_b.astype(float)
    X["switch_diff"] = ((a["stance"] == "Switch").astype(float)
                        - (b["stance"] == "Switch").astype(float))

    # Offense of one fighter against the defense of the other
    def matchup(off, landing, defense):
        return (off(a) * landing(a) * (1 - b[defense])
                - off(b) * landing(b) * (1 - a[defense]))

    X["strike_matchup"] = matchup(lambda f: f["slpm"],
                                  lambda f: 1.0, "str_def")
    X["takedown_matchup"] = matchup(lambda f: f["td15"],
                                    lambda f: 1.0, "td_def")
    X["submission_matchup"] = (a["sub15"] * (1 - b["td_def"])
                               - b["sub15"] * (1 - a["td_def"]))

    def striking(f):
        return f["slpm"] * f["str_acc"] + 0.5 * f["kd15"]

    def grappling(f):
        return f["td15"] * f["td_acc"] + 0.5 * f["sub15"] + f["ctrl_share"]

    X["striker_vs_grappler"] = (
        np.log((striking(a) + 0.1) / (grappling(a) + 0.1))
        - np.log((striking(b) + 0.1) / (grappling(b) + 0.1)))

    X["open_stance"] = (south_a ^ south_b).astype(float)
    X["min_experience"] = np.minimum(a["n_fights"], b["n_fights"])
    X["avg_weight_lbs"] = (a["natural_lbs"] + b["natural_lbs"]) / 2
    # Missing physicals: 0 means "no known difference"
    return X[FEATURES].astype(float).fillna(0.0)


def swap_features(X):
    """Exact features of the reversed matchup."""
    swapped = X.copy()
    swapped[DIFF_FEATURES] = -swapped[DIFF_FEATURES]
    return swapped


def swap_labels(y):
    """F1 win <-> F2 win; a draw stays a draw."""
    return np.array([1, 0, 2])[np.asarray(y)]


class SymmetricModel:
    """Order-invariant wrapper with a small floor on class probabilities."""

    def __init__(self, estimator, base_rates, smoothing=0.02):
        self.estimator = estimator
        self.base_rates = np.asarray(base_rates, dtype=float)
        self.smoothing = smoothing

    def predict_proba(self, X):
        forward = self.estimator.predict_proba(X)
        backward = self.estimator.predict_proba(swap_features(X))
        p = (forward + backward[:, [1, 0, 2]]) / 2
        # Blend with base rates so that no outcome is ever exactly zero
        p = (1 - self.smoothing) * p + self.smoothing * self.base_rates
        return p / p.sum(axis=1, keepdims=True)


def apply_size_prior(probs, lbs_1, lbs_2, cfg):
    """Domain-knowledge adjustment for weight gaps unseen in training."""
    ratio = np.log(lbs_1 / lbs_2)
    excess = max(0.0, abs(ratio) - np.log(cfg["free_ratio"]))
    if excess == 0:
        return probs
    p1, p2, draw = probs
    draw *= np.exp(-cfg["draw_decay"] * excess)
    share = np.clip(p1 / (p1 + p2), 1e-6, 1 - 1e-6)
    logit = (np.log(share / (1 - share))
             + np.sign(ratio) * cfg["strength"] * excess)
    share = 1 / (1 + np.exp(-logit))
    return np.array([share * (1 - draw), (1 - share) * (1 - draw), draw])


def predict_matchup(bundle, fighter_1, fighter_2, weight_1=None,
                    weight_2=None):
    """Probabilities for any two fighters in the lookup table.

    `bundle` holds: model, fighters, clip_bounds, size_prior.
    `weight_1` / `weight_2` override the fight-night weight class in lbs.
    """
    table = bundle["fighters"]
    for name in (fighter_1, fighter_2):
        if name not in table.index:
            raise KeyError(f"Unknown fighter: {name!r}")
    if fighter_1 == fighter_2:
        raise ValueError("Pick two different fighters.")
    a, b = table.loc[[fighter_1]].copy(), table.loc[[fighter_2]].copy()

    lbs = []
    for row, override in ((a, weight_1), (b, weight_2)):
        value = override or row["current_lbs"].iloc[0]
        if pd.isna(value):
            raise ValueError(f"No weight known for {row.index[0]}; pass one.")
        lbs.append(float(value))

    X = build_pair_features(a, b)
    bounds = pd.Series(bundle["clip_bounds"])
    X[DIFF_FEATURES] = X[DIFF_FEATURES].clip(
        lower=-bounds[DIFF_FEATURES], upper=bounds[DIFF_FEATURES], axis=1)

    model_probs = bundle["model"].predict_proba(X)[0]
    final = apply_size_prior(model_probs, lbs[0], lbs[1],
                             bundle["size_prior"])
    return {"probs": dict(zip(CLASSES, final)),
            "model_only": dict(zip(CLASSES, model_probs)),
            "weights": lbs}
