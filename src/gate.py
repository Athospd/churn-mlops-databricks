"""The promotion rule, kept free of Spark and MLflow so it can be unit-tested in milliseconds."""

MAX_AUC_DROP = 0.005


def decide(chall_auc, champ_auc, baseline_auc, max_drop=MAX_AUC_DROP):
    """True if the challenger should become champion. champ_auc is None when there is no champion yet."""
    if champ_auc is None:
        return chall_auc > baseline_auc
    return chall_auc >= champ_auc - max_drop
