from importlib import import_module

import numpy as np
import pandas as pd
import anndata as ad

from Model import compute_interaction_scores

try:
    from Model_fit import fit_differential_ccc
except ModuleNotFoundError as exc:
    if exc.name != "Model_fit":
        raise
    fit_differential_ccc = import_module("Model_fit-2").fit_differential_ccc


def generate_synthetic_snrna(n_donors_per_cond: int = 6, seed: int = 42):
    """
    Creates a synthetic snRNA-seq AnnData object with:
      - 6 Ctrl and 6 Disease donors by default, with Sex balanced across groups
      - 2 brain regions per donor (BA4 and BA9) -> 24 samples total
      - Microglia and Neurons per sample
      - 1 true upregulated Disease L-R pair ('CX3CL1_CX3CR1')
      - 1 region-biased L-R pair ('TNF_TNFRSF1A')
      - 18 null background L-R pairs
    """
    rng = np.random.default_rng(seed)

    lr_list = [
        ("CX3CL1", "CX3CR1"),  # True Disease effect
        ("TNF", "TNFRSF1A"),   # Region effect (BA4 > BA9), no Disease effect
    ] + [(f"LIG{i}", f"REC{i}") for i in range(1, 19)]

    lr_pairs = pd.DataFrame(lr_list, columns=["ligand", "receptor"])
    all_genes = sorted(set(lr_pairs["ligand"]).union(set(lr_pairs["receptor"])))
    gene_idx = {g: i for i, g in enumerate(all_genes)}

    obs_records = []
    expr_rows = []
    sample_meta_records = []

    for cond in ["Ctrl", "Disease"]:
        for d in range(n_donors_per_cond):
            donor_id = f"{cond}_Donor_{d+1}"
            sex = ("F", "M")[d % 2]
            donor_shift = rng.normal(0, 0.15)  # Donor-level random intercept

            for region in ["BA4", "BA9"]:
                sample_id = f"{donor_id}_{region}"
                sample_meta_records.append(
                    {
                        "sample_id": sample_id,
                        "Donor": donor_id,
                        "Sex": sex,
                        "Condition": cond,
                        "Region": region,
                    }
                )

                # Simulate microgliosis in Disease (more microglia per neuron)
                n_mic = rng.integers(60, 100) if cond == "Disease" else rng.integers(30, 50)
                n_neu = rng.integers(80, 120)

                # Generate Microglia expression
                X_mic = rng.exponential(scale=0.3, size=(n_mic, len(all_genes)))
                X_mic *= rng.binomial(1, 0.4, size=X_mic.shape)  # Dropout

                # Inject strong CX3CL1 upregulation in Disease microglia
                if cond == "Disease":
                    X_mic[:, gene_idx["CX3CL1"]] += rng.uniform(1.2, 2.0, size=n_mic) + donor_shift
                else:
                    X_mic[:, gene_idx["CX3CL1"]] += rng.uniform(0.2, 0.6, size=n_mic) + donor_shift

                # Inject regional difference for TNF (higher in BA4)
                if region == "BA4":
                    X_mic[:, gene_idx["TNF"]] += rng.uniform(0.8, 1.4, size=n_mic)

                # Generate Neuron expression
                X_neu = rng.exponential(scale=0.3, size=(n_neu, len(all_genes)))
                X_neu *= rng.binomial(1, 0.4, size=X_neu.shape)
                X_neu[:, gene_idx["CX3CR1"]] += rng.uniform(0.8, 1.5, size=n_neu)
                X_neu[:, gene_idx["TNFRSF1A"]] += rng.uniform(0.8, 1.5, size=n_neu)

                X_sample = np.clip(np.vstack([X_mic, X_neu]), 0, None)
                expr_rows.append(X_sample)

                obs_records.extend(
                    [{"sample_id": sample_id, "cell_type": "Microglia"}] * n_mic
                    + [{"sample_id": sample_id, "cell_type": "Neuron"}] * n_neu
                )

    X_full = np.vstack(expr_rows)
    obs_df = pd.DataFrame(obs_records)
    obs_df.index = obs_df.index.astype(str)
    var_df = pd.DataFrame(index=all_genes)
    adata = ad.AnnData(X=X_full, obs=obs_df, var=var_df)
    sample_meta = pd.DataFrame(sample_meta_records)

    return adata, lr_pairs, sample_meta


if __name__ == "__main__":
    print("Generating synthetic multi-donor, two-region (BA4/BA9) snRNA-seq dataset...")
    adata, lr_pairs, sample_meta = generate_synthetic_snrna(n_donors_per_cond=6)

    # --- Mode 1: Default Per-Neuron Signaling Load (mic_neu_ratio=False) ---
    print("\n--- Running Mode 1: Per-Neuron Signal Load (mic_neu_ratio=False) ---")
    scores_default, kh_val = compute_interaction_scores(
        adata=adata,
        lr_pairs=lr_pairs,
        mic_neu_ratio=False,
    )
    print(f"Calibrated Kh: {kh_val:.4f}")

    res_default = fit_differential_ccc(
        scores_df=scores_default,
        sample_meta=sample_meta,
        ref_condition="Ctrl",
        target_condition="Disease",
        donor_col="Donor",
        region_col="Region",
        extra_covariates=["Sex"],
    )
    if res_default.empty:
        raise RuntimeError("No interaction models were fitted in the per-neuron mode.")
    print(res_default.head(5).to_string(index=False))

    # --- Mode 2: Microglia-to-Neuron Ratio Weighted (mic_neu_ratio=True) ---
    print("\n--- Running Mode 2: Microglia-to-Neuron Ratio (mic_neu_ratio=True) ---")
    scores_ratio, kh_ratio = compute_interaction_scores(
        adata=adata,
        lr_pairs=lr_pairs,
        mic_neu_ratio=True,
    )
    print(f"Calibrated Kh (ratio-adjusted): {kh_ratio:.4f}")

    res_ratio = fit_differential_ccc(
        scores_df=scores_ratio,
        sample_meta=sample_meta,
        ref_condition="Ctrl",
        target_condition="Disease",
        donor_col="Donor",
        region_col="Region",
        extra_covariates=["Sex"],
    )
    if res_ratio.empty:
        raise RuntimeError("No interaction models were fitted in the ratio-weighted mode.")
    print(res_ratio.head(5).to_string(index=False))
