# Shahbazi et al. preprint figures and statistics

Open the notebook for the result you are reading. Each notebook links to the inputs and the workflow that prepared them.

| Result | Where to look |
| --- | --- |
| Figure 1A and 1B, generalization heatmaps and paired tests | [Model generalization](01_Generalization.ipynb), panels A and B |
| Figure 1C, held-out Ridge and NNLS prediction | [Model generalization](01_Generalization.ipynb), panel C |
| Tests comparing Ridge, NNLS, and NPLS, and the mixed-effects model | [Model generalization](01_Generalization.ipynb), after panel C |
| Figure 2B and 2C, cerebellar regions and weight correlation | [Model weights](02_weightanalysis.ipynb), panels B and C |
| Weight sparsity and Ridge–NNLS overlap and correlation | [Model weights](02_weightanalysis.ipynb), reported weight summaries |
| Figure 3A and 3B, convergence and network size | [Yeo networks](03_yeonetworks.ipynb), panels A and B |
| Network exclusion during training and Yeo projection maps | [Yeo networks](03_yeonetworks.ipynb), after panel B |
| Unilateral and bilateral prediction loss after Limbic B exclusion | [Limbic B exclusion](04_limbicB.ipynb) |

The table reflects the panels and tests implemented in the current notebooks. Figure numbering and coverage can be reconciled with the manuscript as it develops.

## Run the notebooks

From the repository root, install the figure dependencies in a Python 3.10 or 3.11 environment and open Jupyter.

```sh
python -m pip install notebook numpy==1.24.4 pandas==2.0.3 scipy==1.10.1 \
  matplotlib==3.7.5 seaborn==0.13.2 statsmodels==0.14.1 nibabel==5.2.1 SUITPy==1.3.2
python -m notebook notebooks
```

Open this folder in Jupyter and run the notebook top to bottom with its working directory set to this folder. The notebooks read the committed [TSVs](../../tsv) and [GIFTI maps](assets). SUITPy supplies the flatmap geometry. Set `save_plots = True` in a notebook to save panel PDFs to its local `_output/` folder.

For instructions on rebuilding the inputs from lab data and models, see the [source index](sources/README.md).
