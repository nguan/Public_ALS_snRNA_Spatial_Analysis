import numpy as np
import pandas as pd
import scipy.sparse as sp


def load_cellchat_lr_pairs(species: str = "human") -> pd.DataFrame:
    """
    Loads CellChatDB ligand-receptor pairs via LIANA and expands multimeric
    complexes into individual subunit pairs (or keeps single-gene pairs).
    Returns a DataFrame with columns ['ligand', 'receptor'].
    """
    import liana as li

    resource_name = "cellchatdb" if species.lower() == "human" else "mouseconsensus"
    lr_df = li.resource.select_resource(resource_name)

    # Split complexes (e.g., 'ITGAM_ITGB2') into individual subunits
    rows = []
    for _, row in lr_df.iterrows():
        ligands = str(row["ligand"]).split("_")
        receptors = str(row["receptor"]).split("_")
        for lig in ligands:
            for rec in receptors:
                rows.append({"ligand": lig.strip(), "receptor": rec.strip()})

    return pd.DataFrame(rows).drop_duplicates().reset_index(drop=True)


def compute_interaction_scores(
    adata,
    lr_pairs: pd.DataFrame,
    sample_col: str = "sample_id",
    celltype_col: str = "cell_type",
    mic_label: str = "Microglia",
    neu_label: str = "Neuron",
    min_cells: int = 20,
    mic_neu_ratio: bool = False,
    kh: float | None = None,
    scale_quantile: float = 0.99,
) -> tuple[pd.DataFrame, float]:
    """
    Computes per-sample microglia -> neuron interaction scores using a
    fraction-weighted Hill saturation model.

    Parameters
    ----------
    adata : AnnData
        Log-normalized AnnData object (adata.X).
    lr_pairs : pd.DataFrame
        DataFrame with 'ligand' and 'receptor' columns.
    sample_col : str
        Column in adata.obs identifying unique samples (e.g., Donor_Region).
    celltype_col : str
        Column in adata.obs identifying cell types.
    mic_label, neu_label : str
        Labels for microglia and neurons in celltype_col.
    min_cells : int
        Minimum microglia AND neuron count required to retain a sample.
    mic_neu_ratio : bool
        If False (default): Per-neuron signaling load.
        If True: Scales effective ligand by (N_mic / N_neu) in each sample.
    kh : float or None
        Half-saturation constant. If None, defaults to the median of all
        non-zero (L_eff * R_eff) products across samples.
    scale_quantile : float
        Quantile used to normalize gene expression to [0, 1] globally.

    Returns
    -------
    scores_df : pd.DataFrame
        Long-format DataFrame with columns:
        [sample_col, 'lr_pair', 'ligand', 'receptor', 'L_eff', 'R_eff', 'ratio', 'score']
    kh_used : float
        The Kh value used in the Hill equation.
    """
    # Filter LR pairs to genes present in adata
    valid_genes = set(adata.var_names)
    lr_filtered = lr_pairs[
        lr_pairs["ligand"].isin(valid_genes) & lr_pairs["receptor"].isin(valid_genes)
    ].copy()
    lr_filtered["lr_pair"] = lr_filtered["ligand"] + "_" + lr_filtered["receptor"]
    lr_filtered = lr_filtered.drop_duplicates(subset=["lr_pair"]).reset_index(drop=True)

    if lr_filtered.empty:
        raise ValueError("No overlapping L-R genes found between lr_pairs and adata.var_names.")

    # Subset expression matrix to relevant genes and cells
    sub_adata = adata[adata.obs[celltype_col].isin([mic_label, neu_label])].copy()
    all_lr_genes = sorted(set(lr_filtered["ligand"]).union(set(lr_filtered["receptor"])))
    sub_adata = sub_adata[:, all_lr_genes]

    X = sub_adata.X
    if sp.issparse(X):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float64)

    # Globally scale each gene to [0, 1] across the dataset before splitting by sample
    gene_scales = np.quantile(X, scale_quantile, axis=0)
    zero_scale_mask = gene_scales <= 0
    if np.any(zero_scale_mask):
        gene_scales[zero_scale_mask] = np.max(X[:, zero_scale_mask], axis=0)
    gene_scales[gene_scales <= 0] = 1.0  # Prevent division by zero for all-zero genes

    X_scaled = np.clip(X / gene_scales, 0.0, 1.0)
    gene_to_idx = {g: i for i, g in enumerate(all_lr_genes)}

    obs_df = sub_adata.obs[[sample_col, celltype_col]].reset_index(drop=True)
    lig_indices = [gene_to_idx[g] for g in lr_filtered["ligand"]]
    rec_indices = [gene_to_idx[g] for g in lr_filtered["receptor"]]

    records = []
    for sample_id, group in obs_df.groupby(sample_col, observed=True):
        mic_idx = group.index[group[celltype_col] == mic_label].to_numpy()
        neu_idx = group.index[group[celltype_col] == neu_label].to_numpy()

        n_mic = len(mic_idx)
        n_neu = len(neu_idx)
        if n_mic < min_cells or n_neu < min_cells:
            continue

        X_mic = X_scaled[mic_idx, :]
        X_neu = X_scaled[neu_idx, :]

        # Effective expression = mean(scaled_expr) * fraction_expressing
        mic_mean = X_mic.mean(axis=0)
        mic_frac = (X_mic > 0).mean(axis=0)
        L_eff_all = mic_mean * mic_frac

        neu_mean = X_neu.mean(axis=0)
        neu_frac = (X_neu > 0).mean(axis=0)
        R_eff_all = neu_mean * neu_frac

        L_eff = L_eff_all[lig_indices]
        R_eff = R_eff_all[rec_indices]

        cell_ratio = (n_mic / n_neu) if mic_neu_ratio else 1.0
        product = (cell_ratio * L_eff) * R_eff

        for i in range(len(lr_filtered)):
            records.append(
                {
                    sample_col: sample_id,
                    "lr_pair": lr_filtered["lr_pair"].iat[i],
                    "ligand": lr_filtered["ligand"].iat[i],
                    "receptor": lr_filtered["receptor"].iat[i],
                    "L_eff": L_eff[i],
                    "R_eff": R_eff[i],
                    "ratio": cell_ratio,
                    "product": product[i],
                }
            )

    scores_df = pd.DataFrame(records)
    if scores_df.empty:
        raise ValueError("No samples met the minimum cell count threshold.")

    # Calibrate Kh to the median non-zero product across samples if not provided
    if kh is None:
        non_zero_prods = scores_df.loc[scores_df["product"] > 0, "product"]
        kh_used = float(np.median(non_zero_prods)) if len(non_zero_prods) > 0 else 0.5
    else:
        kh_used = float(kh)

    # Hill equation: S = (L * R) / (Kh + L * R)
    scores_df["score"] = scores_df["product"] / (kh_used + scores_df["product"])
    scores_df = scores_df.drop(columns=["product"])

    return scores_df, kh_used
