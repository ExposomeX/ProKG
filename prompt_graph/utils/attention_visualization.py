import io
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D
from scipy.spatial.distance import cosine

from .link_workflow import read_prediction_pairs


ATTENTION_COLORS = ["#FFFFFF", "#FADBD8", "#E74C3C", "#900C3F"]
ATTENTION_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "attention_cmap",
    ATTENTION_COLORS,
)


def robust_normalize(scores, exponent=2.0):
    """Normalize scores robustly for color mapping."""
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0 or np.ptp(scores) < 1e-12:
        return np.zeros_like(scores)
    low, high = np.percentile(scores, [5, 95])
    normalized = np.clip((scores - low) / (high - low + 1e-12), 0, 1)
    return normalized**exponent


def draw_molecule_attention(molecule, atom_weights):
    """Draw atom and bond attention on one RDKit molecule."""
    drawer = rdMolDraw2D.MolDraw2DCairo(800, 800)
    options = drawer.drawOptions()
    options.useBWAtomPalette = False
    options.bondLineWidth = 3
    options.clearBackground = False
    options.highlightRadius = 0.4
    options.highlightBondWidthMultiplier = 8
    if hasattr(options, "continuousHighlight"):
        options.continuousHighlight = True

    normalized = robust_normalize(atom_weights)
    highlighted_atoms = []
    atom_colors = {}
    for atom_index, weight in enumerate(normalized):
        if weight > 0.02:
            highlighted_atoms.append(atom_index)
            red, green, blue, _ = ATTENTION_CMAP(weight)
            atom_colors[atom_index] = (red, green, blue, 0.75)

    highlighted_bonds = []
    bond_colors = {}
    for bond in molecule.GetBonds():
        first_atom = bond.GetBeginAtomIdx()
        second_atom = bond.GetEndAtomIdx()
        weight = (normalized[first_atom] + normalized[second_atom]) / 2
        if weight > 0.02:
            highlighted_bonds.append(bond.GetIdx())
            red, green, blue, _ = ATTENTION_CMAP(weight)
            bond_colors[bond.GetIdx()] = (red, green, blue, 0.75)

    drawer.DrawMolecule(
        rdMolDraw2D.PrepareMolForDrawing(molecule),
        highlightAtoms=highlighted_atoms,
        highlightAtomColors=atom_colors,
        highlightBonds=highlighted_bonds,
        highlightBondColors=bond_colors,
    )
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA")


def add_attention_colorbar(axis, figure):
    """Add the standard attention scale to a figure."""
    scalar_map = plt.cm.ScalarMappable(
        cmap=ATTENTION_CMAP,
        norm=plt.Normalize(0, 1),
    )
    scalar_map.set_array([])
    colorbar = figure.colorbar(
        scalar_map,
        ax=axis,
        orientation="horizontal",
        fraction=0.046,
        pad=0.04,
    )
    colorbar.set_label("Attention Weight")
    colorbar.outline.set_visible(False)


def load_attention_matrix(weight_path):
    """Load one saved attention tensor and reduce it to a 2D matrix."""
    tensor = torch.load(weight_path, map_location="cpu")
    if not torch.is_tensor(tensor):
        raise TypeError(f"Expected a tensor in {weight_path}")
    while tensor.ndim > 2:
        tensor = tensor.mean(dim=0)
    if tensor.ndim != 2:
        raise ValueError(
            f"Expected a 2D matrix in {weight_path}, "
            f"received {tuple(tensor.shape)}"
        )
    return tensor.detach().cpu().numpy()


def standardized_consensus(all_scores):
    """Combine per-fold atom scores after within-fold standardization."""
    scores = np.asarray(all_scores, dtype=float)
    standardized = (
        scores - scores.mean(axis=1, keepdims=True)
    ) / (scores.std(axis=1, keepdims=True) + 1e-12)
    consensus = standardized.mean(axis=0)
    return (consensus - consensus.min()) / (np.ptp(consensus) + 1e-12)


def plot_fold_stability(all_scores, output_path):
    """Plot per-fold atom attention and summarize fold agreement."""
    scores = np.asarray(all_scores, dtype=float)
    similarities = []
    for first in range(len(scores)):
        for second in range(first + 1, len(scores)):
            if (
                np.linalg.norm(scores[first]) == 0
                or np.linalg.norm(scores[second]) == 0
            ):
                similarities.append(0.0)
            else:
                similarities.append(1 - cosine(scores[first], scores[second]))

    mean_scores = scores.mean(axis=0)
    mean_cv = np.mean(
        scores.std(axis=0) / (np.abs(mean_scores) + 1e-12)
    )
    mean_similarity = float(np.mean(similarities)) if similarities else 1.0

    figure, axis = plt.subplots(figsize=(14, 8))
    colors = sns.color_palette("husl", n_colors=len(scores))
    for fold, fold_scores in enumerate(scores, start=1):
        axis.scatter(
            range(len(fold_scores)),
            fold_scores,
            label=f"Fold {fold}",
            alpha=0.7,
            s=90,
            color=colors[fold - 1],
        )
    axis.plot(
        range(len(mean_scores)),
        mean_scores,
        color="black",
        linestyle="--",
        label="Mean Attention",
    )
    axis.text(
        0.02,
        0.96,
        f"Mean cosine similarity: {mean_similarity:.4f}\n"
        f"Mean CV: {mean_cv:.4f}",
        transform=axis.transAxes,
        va="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )
    axis.set_title("Attention Stability across Five Folds")
    axis.set_xlabel("Atom Index")
    axis.set_ylabel("Maximum Attention Score")
    axis.legend()
    axis.grid(axis="y", linestyle=":", alpha=0.6)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def visualize_attention_pair(
    *,
    target_e,
    target_p,
    smiles,
    sample_file,
    attention_root,
    visualization_root,
    task_num=5,
    samples=None,
):
    """Create fold-level and consensus plots for one specified E-P pair."""
    if samples is None:
        samples = read_prediction_pairs(sample_file)
    target_e = str(target_e)
    target_p = str(target_p)
    matches = samples[
        (samples["E"] == target_e) & (samples["P"] == target_p)
    ]
    if matches.empty:
        raise ValueError(
            f"E={target_e}, P={target_p} is not in the prediction file"
        )

    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    AllChem.Compute2DCoords(molecule)
    atom_count = molecule.GetNumAtoms()

    attention_root = Path(attention_root)
    matrices = []
    weight_paths = []
    weight_name = f"Attn_Src{target_e}_Tar{target_p}_P2C.pt"
    for fold in range(1, task_num + 1):
        weight_path = attention_root / f"fold_{fold}" / weight_name
        if not weight_path.exists():
            raise FileNotFoundError(f"Missing fold {fold} weight: {weight_path}")
        weight_paths.append(weight_path)
        matrices.append(load_attention_matrix(weight_path))

    common_rows = min(matrix.shape[0] for matrix in matrices)
    common_columns = min(matrix.shape[1] for matrix in matrices)
    if common_columns < atom_count + 1:
        raise ValueError(
            f"Attention matrices contain {common_columns} columns, but the "
            f"molecule requires at least {atom_count + 1}"
        )
    matrices = [
        matrix[:common_rows, :common_columns] for matrix in matrices
    ]

    mean_atom_region = np.mean(matrices, axis=0)[:, 1 : 1 + atom_count]
    row_means = mean_atom_region.mean(axis=1)
    row_cv = mean_atom_region.std(axis=1) / (np.abs(row_means) + 1e-12)
    row_sums = mean_atom_region.sum(axis=1)
    valid_rows = np.where(
        (row_cv > 0.05) & (row_sums > row_sums.mean())
    )[0]
    protein_end = int(valid_rows.max() + 1) if len(valid_rows) else common_rows

    output_dir = Path(visualization_root) / f"E{target_e}_P{target_p}"
    output_dir.mkdir(parents=True, exist_ok=True)
    all_atom_scores = []

    for fold, full_matrix in enumerate(matrices, start=1):
        interaction_matrix = full_matrix[:protein_end, 1 : 1 + atom_count]
        atom_scores = interaction_matrix.max(axis=0)
        all_atom_scores.append(atom_scores)

        figure, axes = plt.subplots(
            1,
            2,
            figsize=(22, 11),
            gridspec_kw={"width_ratios": [1, 1.2]},
        )
        axes[0].imshow(draw_molecule_attention(molecule, atom_scores))
        axes[0].axis("off")
        axes[0].set_title(f"Fold {fold}: Atom Attention")
        add_attention_colorbar(axes[0], figure)
        sns.heatmap(
            interaction_matrix,
            ax=axes[1],
            cmap=ATTENTION_CMAP,
            cbar=False,
        )
        axes[1].set_title(
            f"Interaction Matrix ({protein_end} Protein Tokens)"
        )
        axes[1].set_xlabel("Atom Index")
        axes[1].set_ylabel("Protein Token Index")
        figure.tight_layout()
        figure.savefig(
            output_dir / f"fold_{fold}_attention.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(figure)

    consensus_scores = standardized_consensus(all_atom_scores)
    figure, axis = plt.subplots(figsize=(12, 14))
    axis.imshow(draw_molecule_attention(molecule, consensus_scores))
    axis.axis("off")
    axis.set_title("Five-Fold Consensus Atom Attention")
    add_attention_colorbar(axis, figure)
    figure.savefig(
        output_dir / "consensus_attention.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)

    plot_fold_stability(
        all_atom_scores,
        output_dir / "fold_stability.png",
    )
    atom_summary = pd.DataFrame(
        {
            "atom_index": range(atom_count),
            "atom_symbol": [
                atom.GetSymbol() for atom in molecule.GetAtoms()
            ],
            **{
                f"fold_{fold}_score": scores
                for fold, scores in enumerate(all_atom_scores, start=1)
            },
            "consensus_score": consensus_scores,
        }
    )
    atom_summary.to_csv(
        output_dir / "atom_attention_scores.csv",
        index=False,
    )
    print(f"Visualization output: {output_dir}")
    return {
        "weight_paths": weight_paths,
        "output_dir": output_dir,
        "atom_scores": atom_summary,
    }
