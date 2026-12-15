import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests


def fit_differential_ccc(
    scores_df: pd.DataFrame,
    sample_meta: pd.DataFrame,
    ref_condition: str,
    target_condition: str,
    sample_col: str = "sample_id",
    condition_col: str = "Condition",
    region_col: str | None = "Region",
    donor_col: str = "Donor",
    extra_covariates: list[str] | None = None,
    max_zero_prop: float = 0.95,
) -> pd.DataFrame:
    """
    Fits a linear mixed-effects model (or OLS if 1 sample per donor) for each L-R pair:
        score ~ Condition [+ Region] [+ extra_covariates] [+ (1 | Donor_ID)]
    """
    meta = sample_meta.drop_duplicates(subset=[sample_col]).copy()
    df = scores_df.merge(meta, on=sample_col, how="inner")

    # Validate condition labels
    present_conditions = set(df[condition_col].dropna().unique())
    missing = {ref_condition, target_condition} - present_conditions
    if missing:
        raise ValueError(
            f"Condition(s) {missing} not found in '{condition_col}'. "
            f"Available values: {sorted(present_conditions)}"
        )
    # Keep ref_condition and target_condition 
    keep = df[condition_col].isin([ref_condition, target_condition])

    df = df.loc[keep].copy()
    df[condition_col] = pd.Categorical(
        df[condition_col],
        categories=[ref_condition, target_condition],
    )
    
    # Build fixed-effect formula terms dynamically
    terms = [f"C({condition_col})"]
    if region_col and region_col in df.columns and df[region_col].nunique(dropna=True) > 1:
        terms.append(f"C({region_col})")
    if extra_covariates:
        terms.extend(extra_covariates)

    formula = f"score ~ {' + '.join(terms)}"
    cond_term = f"C({condition_col})[T.{target_condition}]"

    print("Starting model fitting") 
    results = []
    for lr_pair, sub in df.groupby("lr_pair", observed=True):
        # Relaxed zero-inflation filter: require <= max_zero_prop zeros and >= 3 non-zero samples
        zero_prop = (sub["score"] == 0).mean()
        non_zero_count = (sub["score"] > 0).sum()
        if zero_prop > max_zero_prop or non_zero_count < 3:
            continue
        
        mean_target = sub.loc[sub[condition_col] == target_condition, "score"].mean()
        mean_ref = sub.loc[sub[condition_col] == ref_condition, "score"].mean()
        delta_score = mean_target - mean_ref
        
        # Use MixedLM only if at least one donor has >1 sample; otherwise use OLS
        has_repeated_donors = sub[donor_col].nunique() < len(sub)

        if has_repeated_donors:
            model = smf.mixedlm(formula, data=sub, groups=sub[donor_col])
            fit = model.fit(reml=True)
            converged = bool(fit.converged)
            model_type = "LMM"
        else:
            model = smf.ols(formula, data=sub)
            fit = model.fit()
            converged = True
            model_type = "OLS"
        
        if cond_term not in fit.params.index:
            raise KeyError(
                f"{lr_pair!r}: expected coefficient {cond_term!r}. "
                f"Available coefficients: {fit.params.index.tolist()}"
            )
        
        beta = float(fit.params[cond_term])
        se = float(fit.bse[cond_term])
        pval = float(fit.pvalues[cond_term])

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
                "model_type": model_type,
                "converged": converged,
            }
        )

    results_df = pd.DataFrame(results)
    if results_df.empty:
        return results_df

    valid_p = results_df["pval"].notna()
    results_df["fdr"] = np.nan
    results_df.loc[valid_p, "fdr"] = multipletests(
        results_df.loc[valid_p, "pval"], method="fdr_bh"
    )[1]

    return results_df.sort_values("pval", ascending=True).reset_index(drop=True)
