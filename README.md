# ProKG

**Extensible Knowledge Graph-Guided Prediction of Compound–Protein Interactions**

ProKG is an extensible framework for compound–protein interaction (CPI)
prediction. It transfers biological context from a heterogeneous biomedical
knowledge graph to compound–protein queries and supports cold-start prediction,
curriculum learning, uncertainty estimation, and model interpretation.

The accompanying study constructs a CPI-oriented knowledge graph from 21
biomedical resources, comprising approximately 800,000 entities and 6 million
relational triples. ProKG integrates graph encoder pretraining, prompt-guided
adaptation, molecular and protein features, query-specific subgraphs, and
easy-to-hard negative sampling.

<p align="center">
  <img src="./ProKG.png" alt="Overview of the ProKG framework" width="900">
</p>

## Table of Contents

- [Installation](#installation)
- [Data and pretrained resources](#data-and-pretrained-resources)
- [Usage](#usage)
  - [Step 1: Pretrain the graph encoder](#step-1-pretrain-the-graph-encoder)
  - [Step 2: Train downstream and curriculum models](#step-2-train-downstream-and-curriculum-models)
  - [Step 3: Predict compound–protein interactions](#step-3-predict-compoundprotein-interactions)
  - [Step 4: Extract attention-based explanations](#step-4-extract-attention-based-explanations)
  - [Step 5: Generate GraphMask explanations](#step-5-generate-graphmask-explanations)
- [Main output files](#main-output-files)
- [Notes](#notes)
- [Citation](#citation)

## Installation

Clone the repository and enter the project directory:

```bash
git clone https://github.com/ExposomeX/ProKG.git
cd ProKG
```

### Create the environment from YAML

```bash
conda env create -f ProKG_env.yaml
conda activate ProKG
```

### Use the prebuilt environment

A Linux Conda environment with the required CUDA, PyTorch, PyTorch Geometric,
and feature-extraction dependencies is also available from
[Zenodo](https://zenodo.org/records/21531476/files/ProKG_env.tar.gz?download=1).
Extract it into the `envs` directory of your Conda installation:

```bash
export CONDA_ROOT=/path/to/miniconda3
wget -c -O ProKG_env.tar.gz \
  "https://zenodo.org/records/21531476/files/ProKG_env.tar.gz?download=1"
mkdir -p "${CONDA_ROOT}/envs"
tar -xzf ProKG_env.tar.gz -C "${CONDA_ROOT}/envs"
source "${CONDA_ROOT}/bin/activate"
conda activate "${CONDA_ROOT}/envs/ProG"
```

The packed environment was prepared for Linux and requires a compatible NVIDIA
driver and CUDA-capable GPU.

## Data and pretrained resources

Download the prepared BioLink knowledge graph:

```bash
wget -c -O raw.tar.gz \
  "https://zenodo.org/records/21531476/files/raw.tar.gz?download=1"
mkdir -p data/BioLink
tar -xzf raw.tar.gz -C data/BioLink
```

Download the molecular, protein, and text feature modules:

```bash
wget -c -O feature.tar.gz \
  "https://zenodo.org/records/21531476/files/feature.tar.gz?download=1"
mkdir -p prompt_graph
tar -xzf feature.tar.gz -C prompt_graph
```

After extraction, the main resources should be located at:

```text
data/BioLink/raw/
prompt_graph/feature/
```

The knowledge graph, pretrained models, and other supporting resources are
archived at [Zenodo](https://doi.org/10.5281/zenodo.21531475). The FDA-approved
drug dataset was obtained from DrugBank version 5.1.10 and is available from the
[Approved Drug Structure Links](https://go.drugbank.com/releases/5-1-10/downloads/approved-structure-links)
page, subject to DrugBank's access and licensing terms. The Independent Kinase
Assay Dataset is available from
[Zenodo](https://doi.org/10.5281/zenodo.12806494).

## Usage

The three demonstration notebooks can be run independently from the repository
root:

| Notebook | Purpose |
|---|---|
| [`pre_train.ipynb`](./pre_train.ipynb) | Pretrain the BioLink graph encoder |
| [`downstream_task.ipynb`](./downstream_task.ipynb) | Train CPI models, perform curriculum learning, predict new pairs, and extract attention explanations |
| [`graphmask.ipynb`](./graphmask.ipynb) | Train GraphMask and export graph-level explanation data |

Start Jupyter from the project root so that all relative paths resolve
correctly:

```bash
jupyter lab
```

### Step 1: Pretrain the graph encoder

Open [`pre_train.ipynb`](./pre_train.ipynb). The principal model settings are:

| Parameter | Description | Example |
|---|---|---|
| `pretrain_task` | Graph pretraining objective | `Edgepred_Gprompt` |
| `gnn_type` | Graph encoder | `GAT` or `GraphSAGE` |
| `hid_dim` | Hidden representation size | `128` |
| `num_layer` | Number of GNN layers | `2` |
| `epochs` | Maximum pretraining epochs | `200` |
| `pre_train_model_path` | Output checkpoint path | `Experiment/pre_trained_model/BioLink/Edgepred_Gprompt.GAT.128hidden_dim.pth` |

The graph loader reads the following files:

```text
data/BioLink/raw/BioLink_edges.tsv
data/BioLink/raw/BioLink_mapping.txt
data/BioLink/raw/BioLink_feature.txt
```

Run the notebook cells in order. The saved encoder must use the same
`gnn_type`, `hid_dim`, and `num_layer` as the downstream model.

### Step 2: Train downstream and curriculum models

Open [`downstream_task.ipynb`](./downstream_task.ipynb). The downstream feature
input is a CSV table with the columns `smiles`, `uniprot_id`, `label`, and
`sequence`:

```text
data/BioLink/downstream/input.csv
```

The most relevant experiment settings are:

| Parameter | Description | Supported or typical values |
|---|---|---|
| `gnn_type` | Graph encoder; must match pretraining | `GAT`, `GraphSAGE` |
| `prompt_type` | Prompt module | `GPF`, `GPF-plus`, `None` |
| `pre_train_model_path` | Pretrained graph encoder | Path produced in Step 1 |
| `downstream` | Amount of labelled data used | `few_shot`, `zero_shot`, `all_data` |
| `shot_num` | Samples per class in few-shot training | e.g. `10`, `50`, `100` |
| `train_mode` | Entity-partitioning strategy | `Transductive`, `Semi-inductive-e`, `Semi-inductive-p`, `Inductive` |
| `task_num` | Number of folds | `5` |
| `negative_modes_to_train` | Single negative-sampling models to train | Any subset of `random`, `path`, `selftrain`, `similarity`, `cf` |
| `curriculum_levels` | Easy-to-hard curriculum order | Default: `path`, `selftrain`, `cf` |
| `curriculum_total_epochs` | Total curriculum-training budget | `1000` |

The five negative-sampling strategies have different intended difficulty:

| Difficulty | Negative-sampling modes |
|---|---|
| Easy | `path` |
| Medium | `random`, `selftrain` |
| Hard | `similarity`, `cf` |

The default curriculum is:

```text
Path → Self-train → Counterfactual
```

Single-mode training and curriculum learning are separate notebook cells. If
the single-mode checkpoints and split files already exist, skip their training
cell and run the curriculum cell directly. The workflow controls are defined in
the configuration cell; only enable the stage that you intend to run.

Five-fold checkpoints are written to:

```text
Experiment/models/BioLink/GPF-plus/task_1_model.pt
...
Experiment/models/BioLink/GPF-plus/task_5_model.pt

Experiment/models/BioLink/GPF-plus_mode{mode}/
Experiment/models/BioLink/GPF-plus_CL_path_selftrain_cf/
```

### Step 3: Predict compound–protein interactions

Prediction can be run independently with previously trained five-fold models.
Place the prediction input at:

```text
data/BioLink/pre/input.csv
```

The input must contain `smiles`, `uniprot_id`, `label`, and `sequence`. Set:

| Parameter | Purpose |
|---|---|
| `prediction_id` | Identifier used in generated filenames, such as `OOD` or `kinase` |
| `prediction_train_mode` | Partitioning rule used to prepare inference samples |
| `prediction_model_dir` | Directory containing `task_1_model.pt` through `task_5_model.pt` |

The workflow creates or reuses:

```text
data/BioLink/pre/input_sample_{prediction_id}.csv
data/BioLink/pre/test_sample_{prediction_id}.txt
Experiment/induced_graph/BioLink/test/{prediction_id}_induced_graphs_edges_min30_max60.pkl
```

Existing feature files and induced-graph caches are reused unless rebuilding is
explicitly requested.

### Step 4: Extract attention-based explanations

The attention workflow can also run independently. Set
`attention_model_dir` to the five-fold checkpoint directory that should be
interpreted. For visualization of one pair, provide:

| Parameter | Meaning |
|---|---|
| `target_e` | Compound identifier |
| `target_p` | Protein identifier |
| `target_smiles` | Compound SMILES string |

Fold-specific attention tensors are saved without overwriting existing files:

```text
Experiment/attention_weights/{model_name}/fold_1/
...
Experiment/attention_weights/{model_name}/fold_5/
```

Pair-level molecular visualizations and consensus scores are saved to:

```text
data/BioLink/pre/attention_visualization/E{E}_P{P}/
```

### Step 5: Generate GraphMask explanations

Open [`graphmask.ipynb`](./graphmask.ipynb). Important settings include:

| Parameter | Description |
|---|---|
| `gnn_type`, `prompt_type`, `hid_dim`, `num_layer` | Must match the downstream checkpoint |
| `task_id` | Fold-specific model to explain |
| `prediction_id` | Selects the prediction input and induced-graph cache |
| `graphmask_epochs_per_layer` | Training epochs for each GraphMask layer |
| `graphmask_threshold` | Threshold used to select important edges |
| `explanation_layer_select` | Layer aggregation rule |

GraphMask loads the downstream checkpoint from:

```text
Experiment/models/{dataset_name}/{prompt_type}/task_{task_id}_model.pt
```

Its model, explanation weights, and visualization-ready tables are saved under:

```text
Experiment/models/BioLink/GraphMaskExplainer/task_{task_id}/
Experiment/explanations/BioLink/GraphMaskExplainer/task_{task_id}/
Experiment/explanations_data/BioLink/GraphMaskExplainer/task_{task_id}/
```

The final directory contains `edges_{E}_{P}.csv`, `nodes_{E}_{P}.csv`, and a
manifest file. This notebook exports explanation data and does not generate
images.

## Main output files

| Output | Location |
|---|---|
| Pretrained graph encoder | `Experiment/pre_trained_model/BioLink/` |
| Five-fold downstream and curriculum checkpoints | `Experiment/models/BioLink/` |
| Prediction probabilities, labels, and uncertainties | `data/BioLink/pre/results_{prediction_id}.csv` |
| Predictions merged with the original input | `data/BioLink/pre/merged_results_{prediction_id}.csv` |
| Predictions with graph node IDs | `data/BioLink/pre/merged_results_with_ids_{prediction_id}.csv` |
| Attention weights | `Experiment/attention_weights/{model_name}/` |
| Attention visualizations | `data/BioLink/pre/attention_visualization/` |
| GraphMask weights and tables | `Experiment/explanations*/BioLink/GraphMaskExplainer/` |

## Notes

- Run all notebooks from the repository root.
- Pretraining, downstream prediction, and interpretation must use compatible
  GNN architecture and hidden dimensions.
- Five-fold prediction expects `task_1_model.pt` through `task_5_model.pt`.
- Select `prediction_model_dir` and `attention_model_dir` independently so that
  predictions and explanations use the intended negative-sampling or curriculum
  model.
- Cached feature files and induced graphs are reused by default.

## Citation

This repository accompanies:

> **Extensible Knowledge Graph-Guided Prediction of Compound–Protein
> Interactions**

Please cite the accompanying manuscript when using ProKG.
