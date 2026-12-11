# Source workflows for the Shahbazi preprint

The [paper notebooks](../README.md) use the committed tables and map assets. The workflows below show where those inputs come from and require the lab's evaluation files, atlases, or fitted models.

## Lab setup

Set up the project dependencies and confirm `globals.py` resolves the FunctionalFusion and connectivity directories. Launch Jupyter with the parent of the project checkout on `PYTHONPATH` so the `cortico_cereb_connectivity` package is importable. Run each producer from its own notebook directory.

```sh
PYTHONPATH="$(dirname "$PWD"):${PYTHONPATH:-}" python -m notebook notebooks
```

Run from the repository root with the checkout named `cortico_cereb_connectivity`. The export cells write into the checkout. Use a separate checkout when auditing regenerated inputs against the committed copies.

## Figure 1 · Model generalization

[Group model comparison](../../9.%20Method_comparison/group_model_comparison.ipynb) loads subject-level evaluation summaries from `MNISymC3/eval` using [`run_model.comb_eval`](../../../run_model.py). It reads single-dataset group and within-dataset leave-one-subject-out evaluations, the averaged-group evaluation, and the global leave-one-dataset-out evaluations. It adjusts predictive correlations using the mean group noise ceiling for each evaluation dataset, selects the regularization settings, and exports [Ridge](../../../tsv/L2reg_heatmap.tsv), [NNLS](../../../tsv/NNLS_heatmap.tsv), and [NPLS](../../../tsv/NPLS_global.tsv).

The committed global rows record log-alpha 4 for Ridge, 1 for NNLS, and 2 for NPLS. The averaged NNLS rows refer to `all_NNLS_Fus-lodo-sc-group-Cavg.tsv`, which was absent from the available lab evaluation directory during verification. Those rows are available in the committed paper table. Regeneration with those rows supplied from the committed table reproduced the subject keys, correlations, and regularization settings across all three tables.

## Figure 2 · Model weights

[Weight inputs](02_Weight_inputs.ipynb) loads the full nine-dataset models in `MNISymC3` with the `Icosahedron1002` cortical parcellation. It scales weights by the cortical predictor norm and normalizes each cerebellar voxel's weight vector. It exports the [voxel](../../../tsv/figure02_voxel_weights.tsv) and [region](../../../tsv/figure02_region_weights.tsv) summaries and the two [map inputs](../assets). The voxel index is zero-based and follows the `MNISymC3` grid's voxel order. The region IDs and map labels come from the Nettekoven Sym32 atlas.

## Figure 3 · Yeo networks

- [Yeo network inputs](03_Yeo_network_inputs.ipynb) uses the same fitted models as Figure 2. Its network-size export reproduces the committed [NNLS](../../../tsv/network_weights_yeo_nnls.tsv) and [Ridge](../../../tsv/network_weights_yeo_ridge.tsv) tables with the recorded `A1_global` and `A4_global` settings. The projection and convergence exports use the `Icosahedron1002` Yeo 17-network labels and the SUIT flatmap. Connectome Workbench is required for the producer's optional cortical CIFTI export.
- [Exclude from training](../../7.%20Networks/exclude_from_train.ipynb) evaluates fitted models trained with and without each Yeo network on the held-out dataset. Select each method in turn and enable `evaluate_ablation` to export the [NNLS](../../../tsv/exclude_train_NNLS_df.tsv) and [Ridge](../../../tsv/exclude_train_L2reg_df.tsv) tables. Re-evaluating the Visual A exclusion on MDTB reproduced the committed scores for both methods. The [model training and evaluation script](../../../scripts/script_train_eval_models_bayes.py) contains the upstream fitting workflow.

## Limbic B exclusion

[OF necessity](../../7.%20Networks/OF_necessity.ipynb#regional-tests-across-subjects-and-datasets) compares full and retrained no-Limbic-B NNLS models on individual targets from the nine held-out datasets. It pairs the saved group cortical predictions with current individual targets using the archived condition and half labels. Social's current mean target differs from its archived group target. It exports the [paired subject scores](../../../tsv/limbicB_regional_scores.tsv) and [unilateral and bilateral tests](../../../tsv/limbicB_regional_stats.tsv) across subjects and across dataset means. The [paper summary](../04_limbicB.ipynb) shows the positive losses that meet the unadjusted threshold.
