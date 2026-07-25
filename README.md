# ProKG

**Extensible Knowledge Graph-Guided Prediction of Compound-Protein Interactions**

ProKG is an extensible framework for compound-protein interaction (CPI)
prediction. It transfers biological context from a heterogeneous biomedical
knowledge graph to compound-protein queries and supports cold-start prediction,
curriculum learning, uncertainty estimation, and model interpretation.

The accompanying study constructs a CPI-oriented knowledge graph from 21
biomedical resources, containing approximately 800,000 entities and 6 million
relational triples. ProKG combines graph encoder pretraining, prompt-guided
adaptation, molecular and protein features, query-specific subgraphs, and
easy-to-hard negative sampling.

<p align="center">
  <img src="./ProKG.png" alt="Overview of the ProKG framework" width="900">
</p>

## Installation and data download

### 1. Create or download the Conda environment

The project requires a CUDA-compatible PyTorch environment with PyTorch
Geometric, pandas, scikit-learn, Transformers, RDKit, UniMol Tools, and the
ESM/CLEAN dependencies.

You can create the environment from the provided
[`ProKG_env.yaml`](./ProKG_env.yaml) file:

```bash
cd ProKG
conda env create -f ProKG_env.yaml
conda activate ProKG
```

Alternatively, you can download the
[prebuilt ProKG Conda environment](https://zenodo.org/records/21531476/files/ProKG_env.tar.gz?download=1)
from Zenodo and extract it into the `envs` directory of your Conda
installation. Here, `${CONDA_ROOT}` is the directory where Miniconda or
Anaconda is installed. For example, it may be `/home/user/miniconda3`.

```bash
export CONDA_ROOT=/path/to/miniconda3

wget -c -O ProKG_env.tar.gz \
  "https://zenodo.org/records/21531476/files/ProKG_env.tar.gz?download=1"

mkdir -p "${CONDA_ROOT}/envs"
tar -xzf ProKG_env.tar.gz -C "${CONDA_ROOT}/envs"
source "${CONDA_ROOT}/bin/activate"
conda activate "${CONDA_ROOT}/envs/ProG"
```

The archive was prepared on Linux with CUDA support. Using a compatible Linux
system, NVIDIA driver, and CUDA-capable GPU is recommended.

### 2. Download the BioLink knowledge graph

You can build the BioLink knowledge graph using the project preprocessing
workflow, or download the
[prepared raw BioLink data](https://zenodo.org/records/21531476/files/raw.tar.gz?download=1)
from Zenodo.

Run the following commands from the ProKG repository root:

```bash
wget -c -O raw.tar.gz \
  "https://zenodo.org/records/21531476/files/raw.tar.gz?download=1"

mkdir -p data/BioLink
tar -xzf raw.tar.gz -C data/BioLink
```

After extraction, the knowledge-graph files should be available under:

```text
data/BioLink/raw/
```

### 3. Download the feature modules

The molecular, protein, and text feature modules can be downloaded as a
[prepared feature archive](https://zenodo.org/records/21531476/files/feature.tar.gz?download=1).

Run the following commands from the repository root:

```bash
wget -c -O feature.tar.gz \
  "https://zenodo.org/records/21531476/files/feature.tar.gz?download=1"

mkdir -p prompt_graph
tar -xzf feature.tar.gz -C prompt_graph
```

After extraction, verify that the feature modules are located at:

```text
prompt_graph/feature/
```

## Demo notebooks

| Notebook | Description |
|---|---|
| [`pre_train.ipynb`](./pre_train.ipynb) | Pretrain the BioLink graph encoder |
| [`downstream_task.ipynb`](./downstream_task.ipynb) | Train CPI models, run curriculum learning, predict new pairs, and extract attention explanations |
| [`graphmask.ipynb`](./graphmask.ipynb) | Train GraphMask and export graph explanation data |

Run Jupyter from the project root so that all relative paths resolve correctly:

```bash
cd /path/to/ProKG
jupyter lab
```

## 1. Pretraining demo

Open [`pre_train.ipynb`](./pre_train.ipynb) and configure:

```python
pretrain_task = "Edgepred_Gprompt" 
gnn_type = "GAT"                   
device = 0
epochs = 200
```

Run the cells in order to pretrain the graph encoder. Checkpoints are saved
under:

```text
Experiment/pre_trained_model/BioLink/
```

The final notebook cell optionally loads the saved checkpoint for feature
extraction.

## 2. Downstream CPI demo

Open [`downstream_task.ipynb`](./downstream_task.ipynb).

The notebook supports:

- base downstream training;
- five negative-sampling modes: `path`, `random`, `selftrain`, `similarity`,
  and `cf`;
- easy-to-hard curriculum learning;
- five-fold prediction;
- attention-weight extraction and molecular visualization.

The standard curriculum is:

```text
Path (easy) -> Self-train (medium) -> CF (hard)
```

### Common execution modes

Train individual negative-sampling models and the curriculum model:

```python
args.run_base_stage = False
args.run_individual_negative_training = True
args.run_curriculum = True
args.run_prediction = False
args.run_attention_extraction = False
```

Run curriculum learning from saved individual models:

```python
args.run_individual_negative_training = False
args.run_curriculum = True
```

Run prediction only with existing five-fold models:

```python
args.run_base_stage = False
args.run_individual_negative_training = False
args.run_curriculum = False
args.run_prediction = True
args.run_attention_extraction = False
```

Set the prediction checkpoint directory with:

```python
args.prediction_model_dir = (
    "./Experiment/models/BioLink/GPF-plus_CL_path_selftrain_cf"
)
```

Prediction results are saved under:

```text
data/BioLink/pre/
```

Run attention interpretation only:

```python
args.run_prediction = False
args.run_attention_extraction = True
args.attention_model_dir = (
    "./Experiment/models/BioLink/GPF-plus_CL_path_selftrain_cf"
)
```

To visualize one compound-protein pair, set:

```python
args.target_e = "compound_id"
args.target_p = "protein_id"
args.target_smiles = "SMILES"
```

Attention weights and visualization results are saved under:

```text
Experiment/attention_weights/
data/BioLink/pre/attention_visualization/
```

Keep the following settings to reuse existing samples and induced graphs:

```python
args.force_rebuild_samples = False
args.force_rebuild_graphs = False
```

## 3. GraphMask demo

Open [`graphmask.ipynb`](./graphmask.ipynb).

The notebook contains three stages:

1. Train a GraphMask explainer for one fold-specific CPI model.
2. Export one explanation-weight PKL for each prediction graph.
3. Generate edge- and node-level CSV files for visualization.

The stages are controlled independently:

```python
args.run_graphmask_training = True
args.run_weight_export = True
args.run_visualize_data_export = True
```

If the GraphMask model already exists:

```python
args.run_graphmask_training = False
```

GraphMask outputs are saved under:

```text
Experiment/models/BioLink/GraphMaskExplainer/
Experiment/explanations/BioLink/GraphMaskExplainer/
Experiment/explanations_data/BioLink/GraphMaskExplainer/
```

Ensure that `gnn_type`, `prompt_type`, hidden dimension, and layer number match
the downstream model being explained.

## Notes

- Run all notebooks from the repository root.
- Pretraining, downstream prediction, and explanation must use compatible model
  configurations.
- Five-fold prediction expects `task_1_model.pt` through `task_5_model.pt`.
- Existing feature files and induced-graph PKLs are reused unless rebuilding is
  explicitly requested.

## Manuscript

This repository accompanies:

> **Extensible Knowledge Graph-Guided Prediction of Compound-Protein
> Interactions**

Please cite the accompanying manuscript when using ProKG.
