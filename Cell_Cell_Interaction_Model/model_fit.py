import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests


def fit_differential_ccc(
    scores_df: pd.DataFrame,
    sample_meta: pd.DataFrame,
    sample_col: str = "sample_id",
    condition_col: str = "Condition",
    region_col: str = "Region",
    donor_col: str = "Donor_ID",
    ref_condition: str = "Ctrl",
    target_condition: str = "Disease",
    extra_covariates: list[str] | None = None,
    max_zero_prop: float = 0.5,
) -> pd.DataFrame:
    """
    Fits a linear mixed-effects model for each L-R pair:
        score ~ Condition + Region + [extra_covariates] + (1 | Donor_ID)

    Parameters
    ----------
    scores_df : pd.DataFrame
        Output DataFrame from compute_interaction_scores().
    sample_meta : pd.DataFrame
        Sample-level metadata containing sample_col, condition_col, region_col, donor_col.
    ref_condition : str
        Reference level for Condition (e.g., 'Ctrl').
    target_condition : str
        Comparison level for Condition (e.g., 'Disease').
    extra_covariates : list[str] or None
        Optional fixed-effect covariates (e.g., ['Age', 'Sex', 'PMI']).
    max_zero_prop : float
        Drop L-R pairs where score == 0 in more than this fraction of samples.

    Returns
    -------
    results_df : pd.DataFrame
        Sorted differential communication results with beta, SE, pval, and FDR.
    """
    meta = sample_meta.drop_duplicates(subset=[sample_col]).copy()
    df = scores_df.merge(meta, on=sample_col, how="inner")

    # Enforce categorical reference level so beta reflects (Target - Ref)
    df[condition_col] = pd.Categorical(
        df[condition_col], categories=[ref_condition, target_condition], ordered=False
    )

    covar_str = ""
    if extra_covariates:
        covar_str = " + " + " + ".join(extra_covariates)

    formula = f"score ~ C({condition_col}) + C({region_col}){covar_str}"
    cond_term = f"C({condition_col})[T.{target_condition}]"

    results = []
    for lr_pair, sub in df.groupby("lr_pair", observed=True):
        # Filter out heavily zero-inflated pairs
        zero_prop = (sub["score"] == 0).mean()
        if zero_prop > max_zero_prop or sub["score"].nunique() < 3:
            continue

        mean_target = sub.loc[sub[condition_col] == target_condition, "score"].mean()
        mean_ref = sub.loc[sub[condition_col] == ref_condition, "score"].mean()
        delta_score = mean_target - mean_ref

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = smf.mixedlm(formula, data=sub, groups=sub[donor_col])
                fit = model.fit(reml=True)

            if cond_term in fit.params:
                beta = float(fit.params[cond_term])
                se = float(fit.bse[cond_term])
                pval = float(fit.pvalues[cond_term])
                converged = bool(fit.converged)
            else:
                continue

        except Exception:
            continue

        results.append(
            {
                "lr_pair": lr_pair,
                "ligand": sub["ligand"].iat[0],
                "receptor": sub["receptor"].iat[0],
                f"mean_{target_condition}": mean_target,
                f"mean_{ref_condition}": mean_ref,
                "delta_score": delta_score,
                "beta_condition": beta,
                "se_condition": se,
                "pval": pval,
                "converged": converged,
            }
        )

    results_df = pd.DataFrame(results)
    if results_df.empty:
        return results_df

    # Benjamini-Hochberg FDR adjustment across all tested L-R pairs
    valid_p = results_df["pval"].notna()
    results_df["fdr"] = np.nan
    results_df.loc[valid_p, "fdr"] = multipletests(
        results_df.loc[valid_p, "pval"], method="fdr_bh"
    )[1]

    return results_df.sort_values("pval", ascending=True).reset_index(drop=True)
