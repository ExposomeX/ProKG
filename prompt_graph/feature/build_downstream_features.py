from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
KG_FEATURE_DIR = SCRIPT_DIR / "KG"

DEFAULT_BIOLINK_DIR = REPO_ROOT / "data" / "BioLink"
DEFAULT_MODE = "downstream"
DEFAULT_DOWNSTREAM_INPUT = DEFAULT_BIOLINK_DIR / DEFAULT_MODE / "input.csv"
DEFAULT_UNIPROT_XLSX = (
    REPO_ROOT / "prompt_graph" / "feature" / "uniprotkb_AND_model_organism_9606_2026_07_07.xlsx"
)
DEFAULT_CHEMBERT_DIR = KG_FEATURE_DIR / "ChemBERT"
DEFAULT_UNIMOL_DIR = KG_FEATURE_DIR / "UniMol"
DEFAULT_PROTT5_DIR = KG_FEATURE_DIR / "prot_t5"
DEFAULT_CLEAN_APP_DIR = SCRIPT_DIR / "protein" / "CLEAN-main" / "app"


def default_work_dir(mode: str) -> Path:
    if mode not in {"downstream", "pre"}:
        raise ValueError(f"Unsupported mode: {mode}. Expected 'downstream' or 'pre'.")
    return DEFAULT_BIOLINK_DIR / mode


def edge_output_filename(mode: str, sample_id: str = "") -> str:
    if mode == "downstream":
        return "EPInet_input.csv"
    if mode != "pre":
        raise ValueError(f"Unsupported mode: {mode}. Expected 'downstream' or 'pre'.")

    sample_id = str(sample_id).strip()
    if sample_id:
        return f"input_sample_{sample_id}.csv"
    return "input_sample.csv"


@contextmanager
def pushd(path: Path):
    old_cwd = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old_cwd)


def _require_file(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{description} not found: {path}")


def _read_csv_text(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _blank_missing(series: pd.Series) -> pd.Series:
    values = series.astype(str).str.strip()
    return values.mask(values.str.lower().isin({"", "nan", "none", "null"}), "")


def _identity_tqdm(iterable, **_):
    """Return an iterable unchanged when tqdm is unavailable."""
    return iterable


def build_matched_downstream_table(
    downstream_input_csv: Path,
    uniprot_xlsx: Path,
    output_dir: Path,
    keep_intermediate_dti: bool = False,
) -> pd.DataFrame:
    """Use provided sequence or match uniprot_id against UniProt Entry."""
    _require_file(downstream_input_csv, "Downstream input.csv")
    _require_file(uniprot_xlsx, "UniProt xlsx")
    output_dir.mkdir(parents=True, exist_ok=True)

    input_df = _read_csv_text(downstream_input_csv)
    required_input_cols = ["smiles", "uniprot_id", "label", "sequence"]
    missing_input = [col for col in required_input_cols if col not in input_df.columns]
    if missing_input:
        raise KeyError(f"{downstream_input_csv} missing columns: {missing_input}")

    uniprot_df = pd.read_excel(uniprot_xlsx, dtype=str, keep_default_na=False)
    required_uniprot_cols = ["Entry", "Sequence"]
    missing_uniprot = [col for col in required_uniprot_cols if col not in uniprot_df.columns]
    if missing_uniprot:
        raise KeyError(f"{uniprot_xlsx} missing columns: {missing_uniprot}")

    input_df = input_df[required_input_cols].copy()
    input_df["smiles"] = input_df["smiles"].astype(str).str.strip()
    input_df["uniprot_id"] = input_df["uniprot_id"].astype(str).str.strip()
    input_df["sequence"] = _blank_missing(input_df["sequence"])

    uniprot_df = uniprot_df[required_uniprot_cols].copy()
    uniprot_df["Entry"] = uniprot_df["Entry"].astype(str).str.strip()
    uniprot_df["Sequence"] = uniprot_df["Sequence"].astype(str).str.strip()
    uniprot_df = uniprot_df.drop_duplicates(subset=["Entry"], keep="first")

    merged_df = input_df.merge(
        uniprot_df,
        how="left",
        left_on="uniprot_id",
        right_on="Entry",
        validate="many_to_one",
    )

    provided_sequence = _blank_missing(merged_df["sequence"])
    matched_sequence = _blank_missing(merged_df["Sequence"])
    merged_df["final_sequence"] = provided_sequence.where(provided_sequence != "", matched_sequence)

    unmatched_mask = merged_df["final_sequence"].isna() | (merged_df["final_sequence"].astype(str).str.strip() == "")
    unmatched_p = merged_df.loc[unmatched_mask, "uniprot_id"].drop_duplicates().sort_values()
    unmatched_path = output_dir / "unmatched_P.csv"
    pd.DataFrame({"P": unmatched_p}).to_csv(unmatched_path, index=False)

    matched_df = merged_df.loc[~unmatched_mask, ["smiles", "uniprot_id", "label", "final_sequence"]].copy()
    matched_df = matched_df.rename(
        columns={
            "uniprot_id": "target_uniprot_id",
            "final_sequence": "sequence",
        }
    )
    matched_df = matched_df[["smiles", "target_uniprot_id", "label", "sequence"]]

    intermediate_path = output_dir / "dti_positive_samples.csv"
    if keep_intermediate_dti:
        matched_df.to_csv(intermediate_path, index=False)
        print(f"Intermediate dti_positive_samples.csv saved to: {intermediate_path}")
    elif intermediate_path.exists():
        intermediate_path.unlink()

    print(f"Matched rows: {len(matched_df)}")
    print(f"Unmatched unique P values: {len(unmatched_p)}")
    print(f"Unmatched P report: {unmatched_path}")
    return matched_df


def create_kg_input_files(df: pd.DataFrame, output_dir: Path, edge_output_name: str) -> None:
    """Create edge sample file, E_entities.txt and P_feature_input.csv."""
    output_dir.mkdir(parents=True, exist_ok=True)

    required_columns = ["smiles", "target_uniprot_id", "label", "sequence"]
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise KeyError(f"Matched downstream table missing columns: {missing_cols}")

    df_processed = df[required_columns].copy()
    df_processed = df_processed.rename(columns={"smiles": "E", "target_uniprot_id": "P"})
    edge_output_path = output_dir / edge_output_name
    df_processed[["E", "P", "label"]].to_csv(edge_output_path, index=False)

    df_valid = df_processed.dropna(subset=["E", "P"]).copy()
    unique_e = df_valid["E"].drop_duplicates().tolist()
    with (output_dir / "E_entities.txt").open("w", encoding="utf-8", newline="\n") as f:
        for e_value in unique_e:
            f.write(str(e_value).strip() + "\n")

    df_p_clean = df_processed.dropna(subset=["P", "sequence"]).copy()
    df_p_unique = df_p_clean.drop_duplicates(subset=["P"]).copy()
    p_feature_df = pd.DataFrame(
        {
            "protein_ID": df_p_unique["P"].values,
            "Sequence": df_p_unique["sequence"].values,
        }
    )
    p_feature_df.insert(1, "EC number", "")
    p_feature_df.to_csv(output_dir / "P_feature_input.csv", sep="\t", index=False)

    print(f"{edge_output_name} saved to: {edge_output_path}")
    print(f"E_entities.txt unique E count: {len(unique_e)}")
    print(f"P_feature_input.csv unique P count: {len(p_feature_df)}")


class SmilesDataset:
    def __init__(self, smiles_list: list[str]):
        self.smiles = smiles_list

    def __len__(self) -> int:
        return len(self.smiles)

    def __getitem__(self, idx: int) -> str:
        return self.smiles[idx]


def extract_smiles_features(
    e_entities_txt: Path,
    output_csv: Path,
    local_model_path: Path,
    batch_size: int = 1024,
    max_length: int = 512,
    device_id: str = "cuda:0",
    num_workers: int = 4,
) -> None:
    """Extract ChemBERT [CLS] embeddings for unique SMILES."""
    _require_file(e_entities_txt, "E_entities.txt")
    _require_file(local_model_path, "ChemBERT model directory")

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, RobertaModel

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = _identity_tqdm

    device = torch.device(device_id if torch.cuda.is_available() else "cpu")
    print(f"Using device for ChemBERT: {device}")

    tokenizer = AutoTokenizer.from_pretrained(str(local_model_path))
    try:
        model_chem = RobertaModel.from_pretrained(
            str(local_model_path),
            num_labels=2,
            add_pooling_layer=True,
            weights_only=False,
        ).to(device)
    except TypeError:
        model_chem = RobertaModel.from_pretrained(
            str(local_model_path),
            num_labels=2,
            add_pooling_layer=True,
        ).to(device)
    model_chem.eval()

    df = pd.read_csv(e_entities_txt, header=None, names=["SMILES"], dtype=str, keep_default_na=False)
    smiles_list = df["SMILES"].drop_duplicates().tolist()
    dataset = SmilesDataset(smiles_list)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["SMILES", "features"])
        for batch_smiles in tqdm(dataloader, desc="Extracting ChemBERT embeddings"):
            batch_smiles = list(batch_smiles)
            encodings = tokenizer(
                batch_smiles,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(device)

            with torch.no_grad():
                output = model_chem(**encodings)
                batch_embeddings = output.last_hidden_state[:, 0, :].cpu().numpy()

            rows = []
            for smile, embedding in zip(batch_smiles, batch_embeddings):
                embedding_text = ",".join(f"{value:.8f}" for value in embedding)
                rows.append([smile, embedding_text])
            writer.writerows(rows)

    print(f"SMILES features saved to: {output_csv}")


def create_e_feature_expanded(
    smiles_features_csv: Path,
    output_txt_path: Path,
    required_dim: int = 1024,
) -> None:
    """Expand SMILES embeddings into the id + dim_1..dim_N format."""
    _require_file(smiles_features_csv, "smiles_features.csv")

    e_feature = pd.read_csv(smiles_features_csv, dtype=str, keep_default_na=False)
    required_columns = ["SMILES", "features"]
    missing_columns = [col for col in required_columns if col not in e_feature.columns]
    if missing_columns:
        raise KeyError(f"{smiles_features_csv} missing columns: {missing_columns}")

    features_split = e_feature["features"].str.split(",", expand=True)
    features_split = features_split.apply(pd.to_numeric, errors="coerce").fillna(0)
    features_split.columns = [f"dim_{i + 1}" for i in range(features_split.shape[1])]

    expanded = pd.concat([e_feature[["SMILES"]], features_split], axis=1)
    expanded = expanded.rename(columns={"SMILES": "id"})

    current_dim = expanded.shape[1] - 1
    if current_dim < required_dim:
        missing = [f"dim_{i}" for i in range(current_dim + 1, required_dim + 1)]
        zero_df = pd.DataFrame(
            np.zeros((len(expanded), len(missing))),
            columns=missing,
            index=expanded.index,
        )
        expanded = pd.concat([expanded, zero_df], axis=1)
    elif current_dim > required_dim:
        keep_columns = ["id"] + [f"dim_{i}" for i in range(1, required_dim + 1)]
        expanded = expanded[keep_columns]

    output_txt_path.parent.mkdir(parents=True, exist_ok=True)
    expanded.to_csv(output_txt_path, index=False, header=True)
    print(f"E_feature_expanded.txt saved to: {output_txt_path}")
    print(f"E feature shape: {expanded.shape[0]} rows, id + {required_dim} dims")


def _read_unique_smiles(e_entities_txt: Path) -> list[str]:
    _require_file(e_entities_txt, "E_entities.txt")
    df = pd.read_csv(e_entities_txt, header=None, names=["SMILES"], dtype=str, keep_default_na=False)
    return [smiles for smiles in df["SMILES"].drop_duplicates().tolist() if isinstance(smiles, str) and smiles]


def run_unimol_features(
    e_entities_txt: Path,
    output_pkl: Path,
    unimol_weights: Path,
    unimol_dict: Path,
    batch_size: int = 128,
    repair_batch_size: int = 32,
) -> Path:
    """Extract Uni-Mol features without changing process-wide CUDA visibility."""
    _require_file(unimol_weights, "Uni-Mol weights")
    _require_file(unimol_dict, "Uni-Mol dictionary")

    import pickle

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = _identity_tqdm
    from unimol_tools import UniMolRepr

    unique_smiles = _read_unique_smiles(e_entities_txt)
    output_pkl.parent.mkdir(parents=True, exist_ok=True)
    print(f"Uni-Mol molecules to process: {len(unique_smiles)}")

    clf = UniMolRepr(
        data_type="molecule",
        remove_hs=True,
        pretrained_model_path=str(unimol_weights),
        pretrained_dict_path=str(unimol_dict),
    )

    embeddings_dict: dict[str, list[np.ndarray]] = {}
    num_batches = (len(unique_smiles) + batch_size - 1) // batch_size
    for i in tqdm(range(num_batches), desc="Uni-Mol initial extraction"):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, len(unique_smiles))
        batch_smiles = unique_smiles[start_idx:end_idx]
        try:
            reprs = clf.get_repr(batch_smiles, return_atomic_reprs=True)
            cls_reprs = reprs["cls_repr"]
            atomic_reprs = reprs["atomic_reprs"]
            for j, smiles in enumerate(batch_smiles):
                vector = np.array(cls_reprs[j], dtype=np.float32)
                matrix = np.array(atomic_reprs[j], dtype=np.float32)
                embeddings_dict[smiles] = [vector, matrix]
        except Exception as exc:
            print(f"Uni-Mol batch {i} failed and will be repaired later: {exc}")

    with output_pkl.open("wb") as f:
        pickle.dump(embeddings_dict, f)

    return repair_missing_unimol_features(
        e_entities_txt=e_entities_txt,
        pkl_file=output_pkl,
        unimol_weights=unimol_weights,
        unimol_dict=unimol_dict,
        batch_size=repair_batch_size,
    )


def repair_missing_unimol_features(
    e_entities_txt: Path,
    pkl_file: Path,
    unimol_weights: Path,
    unimol_dict: Path,
    batch_size: int = 32,
) -> Path:
    """Fill missing Uni-Mol features and write features/bad_smiles_log.txt."""
    _require_file(pkl_file, "Uni-Mol feature pkl")

    import pickle

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = _identity_tqdm
    from unimol_tools import UniMolRepr

    with pkl_file.open("rb") as f:
        embeddings_dict = pickle.load(f)

    all_smiles = _read_unique_smiles(e_entities_txt)
    missing_smiles = [smiles for smiles in all_smiles if smiles not in embeddings_dict]
    print(f"Uni-Mol existing features: {len(embeddings_dict)}")
    print(f"Uni-Mol missing molecules to repair: {len(missing_smiles)}")

    bad_file = pkl_file.parent / "bad_smiles_log.txt"
    if not missing_smiles:
        if bad_file.exists():
            bad_file.unlink()
        print("Uni-Mol features complete; no bad SMILES found.")
        return pkl_file

    clf = UniMolRepr(
        data_type="molecule",
        remove_hs=True,
        pretrained_model_path=str(unimol_weights),
        pretrained_dict_path=str(unimol_dict),
    )

    success_count = 0
    failed_smiles: list[str] = []
    num_batches = (len(missing_smiles) + batch_size - 1) // batch_size

    for i in tqdm(range(num_batches), desc="Uni-Mol repair"):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, len(missing_smiles))
        batch_smiles = missing_smiles[start_idx:end_idx]

        try:
            reprs = clf.get_repr(batch_smiles, return_atomic_reprs=True)
            cls_reprs = reprs["cls_repr"]
            atomic_reprs = reprs["atomic_reprs"]
            for j, smiles in enumerate(batch_smiles):
                vector = np.array(cls_reprs[j], dtype=np.float32)
                matrix = np.array(atomic_reprs[j], dtype=np.float32)
                embeddings_dict[smiles] = [vector, matrix]
                success_count += 1
        except Exception:
            for smiles in batch_smiles:
                try:
                    single_repr = clf.get_repr([smiles], return_atomic_reprs=True)
                    vector = np.array(single_repr["cls_repr"][0], dtype=np.float32)
                    matrix = np.array(single_repr["atomic_reprs"][0], dtype=np.float32)
                    embeddings_dict[smiles] = [vector, matrix]
                    success_count += 1
                except Exception:
                    failed_smiles.append(smiles)

        if success_count % 1000 == 0 and success_count > 0:
            with pkl_file.open("wb") as f:
                pickle.dump(embeddings_dict, f)

    with pkl_file.open("wb") as f:
        pickle.dump(embeddings_dict, f)

    if failed_smiles:
        with bad_file.open("w", encoding="utf-8", newline="\n") as f:
            for smiles in failed_smiles:
                f.write(smiles + "\n")
        print(f"Bad SMILES written to: {bad_file}")
    elif bad_file.exists():
        bad_file.unlink()

    print(f"Uni-Mol final features: {len(embeddings_dict)}")
    print(f"Uni-Mol repaired: {success_count}, failed: {len(failed_smiles)}")
    print(f"Uni-Mol features saved to: {pkl_file}")
    return pkl_file


def filter_bad_smiles_from_matched_df(
    matched_df: pd.DataFrame,
    bad_smiles_log: Path,
    output_dir: Path,
) -> pd.DataFrame:
    """Remove rows whose smiles failed Uni-Mol parsing and record what was removed."""
    final_bad_smiles_path = output_dir / "bad_smiles_log.txt"
    if not bad_smiles_log.exists():
        if final_bad_smiles_path.exists():
            final_bad_smiles_path.unlink()
        print("No bad_smiles_log.txt found; EPInet_input.csv remains unchanged after Uni-Mol.")
        return matched_df

    bad_smiles = {
        line.strip()
        for line in bad_smiles_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    if not bad_smiles:
        if final_bad_smiles_path.exists():
            final_bad_smiles_path.unlink()
        print("bad_smiles_log.txt is empty; EPInet_input.csv remains unchanged after Uni-Mol.")
        return matched_df

    removed_rows = matched_df[matched_df["smiles"].isin(bad_smiles)].copy()
    filtered_df = matched_df[~matched_df["smiles"].isin(bad_smiles)].copy()

    with final_bad_smiles_path.open("w", encoding="utf-8", newline="\n") as f:
        for smiles in sorted(bad_smiles):
            f.write(smiles + "\n")

    print(f"Bad SMILES unique count: {len(bad_smiles)}")
    print(f"Rows removed from EPInet_input.csv: {len(removed_rows)}")
    print(f"Bad SMILES report: {final_bad_smiles_path}")
    return filtered_df


def extract_prott5_features(
    p_feature_input_csv: Path,
    output_pkl: Path,
    model_path: Path,
    batch_size: int = 1,
    device_id: str = "cuda:0",
    max_length: int = 1024,
) -> Path:
    """Extract ProtT5 global and residue-level protein features."""
    _require_file(p_feature_input_csv, "P_feature_input.csv")
    _require_file(model_path, "ProtT5 model directory")

    import pickle
    import torch
    from transformers import T5EncoderModel, T5Tokenizer

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = _identity_tqdm

    if torch.cuda.is_available():
        device = torch.device(device_id)
    else:
        device = torch.device("cpu")
    print(f"Using device for ProtT5: {device}")

    tokenizer = T5Tokenizer.from_pretrained(str(model_path), do_lower_case=False, local_files_only=True)
    try:
        model = T5EncoderModel.from_pretrained(
            str(model_path),
            local_files_only=True,
            weights_only=False,
            use_safetensors=(model_path / "model.safetensors").exists(),
        )
    except TypeError:
        model = T5EncoderModel.from_pretrained(
            str(model_path),
            local_files_only=True,
            use_safetensors=(model_path / "model.safetensors").exists(),
        )
    model = model.to(device)
    model.eval()

    df = pd.read_csv(p_feature_input_csv, sep="\t", dtype=str, keep_default_na=False)
    required_columns = ["protein_ID", "Sequence"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise KeyError(f"{p_feature_input_csv} missing columns: {missing_columns}")

    df = df.drop_duplicates(subset=["protein_ID"])
    df = df[df["Sequence"].astype(str).str.len() > 0].copy()
    protein_ids = df["protein_ID"].tolist()
    sequences = df["Sequence"].tolist()
    sequences = [
        " ".join(list(seq.replace("U", "X").replace("Z", "X").replace("O", "X").replace("B", "X")))
        for seq in sequences
    ]

    protein_embed_dict: dict[str, list[np.ndarray]] = {}
    num_batches = (len(sequences) + batch_size - 1) // batch_size
    printed_shape = False

    with torch.no_grad():
        for i in tqdm(range(num_batches), desc="ProtT5 extraction"):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(sequences))
            batch_seqs = sequences[start_idx:end_idx]
            batch_ids = protein_ids[start_idx:end_idx]

            try:
                inputs = tokenizer(
                    batch_seqs,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_length,
                    padding=True,
                )
                inputs = {key: value.to(device) for key, value in inputs.items()}
                outputs = model(**inputs)
                embeddings = outputs.last_hidden_state
                attention_mask = inputs["attention_mask"]

                for j, protein_id in enumerate(batch_ids):
                    seq_len = attention_mask[j].sum().item()
                    if seq_len > 1:
                        matrix = embeddings[j, : seq_len - 1, :].cpu().numpy()
                    else:
                        matrix = embeddings[j, :seq_len, :].cpu().numpy()
                    vector = matrix.mean(axis=0)
                    protein_embed_dict[protein_id] = [vector, matrix]

                    if not printed_shape:
                        print(f"ProtT5 check protein ID: {protein_id}")
                        print(f"Vector shape: {vector.shape}")
                        print(f"Matrix shape: {matrix.shape}")
                        printed_shape = True
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    torch.cuda.empty_cache()
                    raise RuntimeError(
                        f"ProtT5 ran out of memory with batch_size={batch_size}. Try --prott5-batch-size 1."
                    ) from exc
                raise

    output_pkl.parent.mkdir(parents=True, exist_ok=True)
    with output_pkl.open("wb") as f:
        pickle.dump(protein_embed_dict, f)
    print(f"ProtT5 features saved to: {output_pkl}")
    return output_pkl


def cleanup_clean_intermediates(clean_app_dir: Path) -> None:
    """Remove CLEAN P_feature_input.csv temporary files to avoid stale reuse."""
    temporary_files = [
        clean_app_dir / "data" / "P_feature_input.csv",
        clean_app_dir / "features" / "P_feature_input.csv",
    ]

    removed = []
    for path in temporary_files:
        if path.exists():
            path.unlink()
            removed.append(str(path))

    if removed:
        print("Removed CLEAN intermediate files:")
        for path in removed:
            print(f"  {path}")


def run_clean_pipeline(
    kg_p_feature_csv: Path,
    clean_app_dir: Path,
    output_fin_csv: Path,
    train_data: str = "split100",
    device_id: str = "cuda:0",
) -> Path:
    """Extract CLEAN protein embeddings without EC prediction or evaluation."""
    _require_file(kg_p_feature_csv, "KG P_feature_input.csv")
    _require_file(clean_app_dir / "CLEAN" / "infer.py", "CLEAN package")

    clean_data_dir = clean_app_dir / "data"
    clean_data_dir.mkdir(parents=True, exist_ok=True)
    clean_p_feature_csv = clean_data_dir / "P_feature_input.csv"
    cleanup_clean_intermediates(clean_app_dir)
    shutil.copy2(kg_p_feature_csv, clean_p_feature_csv)
    print(f"Copied P_feature_input.csv to CLEAN data: {clean_p_feature_csv}")

    try:
        sys.path.insert(0, str(clean_app_dir))
        with pushd(clean_app_dir):
            from CLEAN.infer import extract_embeddings
            from CLEAN.utils import csv_to_fasta, ensure_dirs, retrive_esm1b_embedding

            ensure_dirs("data/esm_data")
            ensure_dirs("data/pretrained")
            csv_to_fasta("data/P_feature_input.csv", "data/P_feature_input.fasta")
            retrive_esm1b_embedding("P_feature_input")
            extract_embeddings(
                train_data,
                "P_feature_input",
                pretrained=True,
                device_id=device_id,
            )

        clean_feature_csv = clean_app_dir / "features" / "P_feature_input.csv"
        _require_file(clean_feature_csv, "CLEAN output feature csv")
        output_fin_csv.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(clean_feature_csv, output_fin_csv)
        print(f"CLEAN final protein features saved to: {output_fin_csv}")
        return output_fin_csv
    finally:
        cleanup_clean_intermediates(clean_app_dir)


def expand_and_merge_features(
    p_feature_fin_csv: Path,
    e_feature_expanded_csv: Path,
    output_txt_path: Path,
    front_zero_dims: int = 384,
    back_zero_dims: int = 512,
) -> None:
    """Pad protein features and concatenate with expanded molecule features."""
    _require_file(p_feature_fin_csv, "P_feature_input_fin.csv")
    _require_file(e_feature_expanded_csv, "E_feature_expanded.txt")

    p_feature = pd.read_csv(p_feature_fin_csv)
    if p_feature.empty:
        raise ValueError(f"{p_feature_fin_csv} is empty")

    p_feature.rename(columns={p_feature.columns[0]: "id"}, inplace=True)
    p_feature.columns = ["id"] + [f"dim_{i}" for i in range(1, len(p_feature.columns))]

    front_zeros = pd.DataFrame(
        np.zeros((len(p_feature), front_zero_dims)),
        columns=[f"dim_pre_{i}" for i in range(1, front_zero_dims + 1)],
    )
    back_zeros = pd.DataFrame(
        np.zeros((len(p_feature), back_zero_dims)),
        columns=[f"dim_post_{i}" for i in range(1, back_zero_dims + 1)],
    )

    expanded_df = pd.concat(
        [
            p_feature[["id"]],
            front_zeros,
            p_feature.iloc[:, 1:],
            back_zeros,
        ],
        axis=1,
    )

    total_dims = front_zero_dims + (len(p_feature.columns) - 1) + back_zero_dims
    expanded_df.columns = ["id"] + [f"dim_{i + 1}" for i in range(total_dims)]

    e_feature = pd.read_csv(e_feature_expanded_csv)
    if e_feature.columns.tolist() != expanded_df.columns.tolist():
        raise ValueError(
            "Column mismatch between protein features and E_feature_expanded.txt. "
            f"Protein columns: {len(expanded_df.columns)}, E columns: {len(e_feature.columns)}"
        )

    combined_df = pd.concat([expanded_df, e_feature], axis=0, ignore_index=True)
    output_txt_path.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(output_txt_path, index=False, header=True)
    print(f"Combined input features saved to: {output_txt_path}")


def cleanup_downstream_intermediates(output_dir: Path, keep_intermediate_dti: bool = False) -> None:
    """Remove temporary downstream files and keep only final deliverables."""
    temporary_files = [
        "dti_positive_samples.csv",
        "E_entities.txt",
        "P_feature_input.csv",
        "smiles_features.csv",
        "E_feature_expanded.txt",
        "P_feature_input_fin.csv",
        "bad_smiles_removed.csv",
        "bad_smiles_removed_rows.csv",
    ]
    if keep_intermediate_dti:
        temporary_files.remove("dti_positive_samples.csv")

    removed = []
    for filename in temporary_files:
        path = output_dir / filename
        if path.exists():
            path.unlink()
            removed.append(filename)

    if removed:
        print(f"Removed intermediate files from {output_dir}: {', '.join(removed)}")
    else:
        print(f"No intermediate files needed cleanup in {output_dir}")


def run_downstream_feature_pipeline(
    mode: str = DEFAULT_MODE,
    sample_id: str = "",
    downstream_input_csv: Path = None,
    uniprot_xlsx: Path = DEFAULT_UNIPROT_XLSX,
    kg_input_dir: Path = None,
    chembert_model_path: Path = DEFAULT_CHEMBERT_DIR,
    unimol_model_dir: Path = DEFAULT_UNIMOL_DIR,
    prott5_model_path: Path = DEFAULT_PROTT5_DIR,
    clean_app_dir: Path = DEFAULT_CLEAN_APP_DIR,
    batch_size: int = 1024,
    max_length: int = 512,
    chembert_device: str = "cuda:0",
    chembert_num_workers: int = 4,
    unimol_batch_size: int = 128,
    unimol_repair_batch_size: int = 32,
    prott5_batch_size: int = 1,
    prott5_device: str = "cuda:0",
    prott5_max_length: int = 1024,
    clean_train_data: str = "split100",
    clean_device: str = "cuda:0",
    e_feature_required_dim: int = 1024,
    keep_intermediate_dti: bool = False,
    keep_intermediate_files: bool = False,
    skip_unimol: bool = False,
    skip_prott5: bool = False,
    skip_chembert: bool = False,
    skip_e_feature_expansion: bool = False,
    skip_clean: bool = False,
    skip_final_merge: bool = False,
) -> dict[str, Path]:
    if mode not in {"downstream", "pre"}:
        raise ValueError(f"Unsupported mode: {mode}. Expected 'downstream' or 'pre'.")

    if kg_input_dir is None:
        kg_input_dir = default_work_dir(mode)
    if downstream_input_csv is None:
        downstream_input_csv = kg_input_dir / "input.csv"

    kg_input_dir = kg_input_dir.resolve()
    edge_output_name = edge_output_filename(mode, sample_id)

    matched_df = build_matched_downstream_table(
        downstream_input_csv.resolve(),
        uniprot_xlsx.resolve(),
        kg_input_dir,
        keep_intermediate_dti=keep_intermediate_dti,
    )
    create_kg_input_files(matched_df, kg_input_dir, edge_output_name=edge_output_name)

    features_dir = kg_input_dir / "features"
    if not skip_unimol:
        run_unimol_features(
            e_entities_txt=kg_input_dir / "E_entities.txt",
            output_pkl=features_dir / "compound_UniMol_NoH.pkl",
            unimol_weights=unimol_model_dir.resolve() / "mol_pre_no_h_220816.pt",
            unimol_dict=unimol_model_dir.resolve() / "mol.dict.txt",
            batch_size=unimol_batch_size,
            repair_batch_size=unimol_repair_batch_size,
        )
        matched_df = filter_bad_smiles_from_matched_df(
            matched_df=matched_df,
            bad_smiles_log=features_dir / "bad_smiles_log.txt",
            output_dir=kg_input_dir,
        )
        create_kg_input_files(matched_df, kg_input_dir, edge_output_name=edge_output_name)

    if not skip_prott5:
        extract_prott5_features(
            p_feature_input_csv=kg_input_dir / "P_feature_input.csv",
            output_pkl=features_dir / "aas_ProtT5_XL_Uniref50.pkl",
            model_path=prott5_model_path.resolve(),
            batch_size=prott5_batch_size,
            device_id=prott5_device,
            max_length=prott5_max_length,
        )

    if not skip_chembert:
        extract_smiles_features(
            e_entities_txt=kg_input_dir / "E_entities.txt",
            output_csv=kg_input_dir / "smiles_features.csv",
            local_model_path=chembert_model_path.resolve(),
            batch_size=batch_size,
            max_length=max_length,
            device_id=chembert_device,
            num_workers=chembert_num_workers,
        )

    if not skip_e_feature_expansion:
        create_e_feature_expanded(
            smiles_features_csv=kg_input_dir / "smiles_features.csv",
            output_txt_path=kg_input_dir / "E_feature_expanded.txt",
            required_dim=e_feature_required_dim,
        )

    p_feature_fin_csv = kg_input_dir / "P_feature_input_fin.csv"
    if not skip_clean:
        run_clean_pipeline(
            kg_p_feature_csv=kg_input_dir / "P_feature_input.csv",
            clean_app_dir=clean_app_dir.resolve(),
            output_fin_csv=p_feature_fin_csv,
            train_data=clean_train_data,
            device_id=clean_device,
        )

    if not skip_final_merge:
        expand_and_merge_features(
            p_feature_fin_csv=p_feature_fin_csv,
            e_feature_expanded_csv=kg_input_dir / "E_feature_expanded.txt",
            output_txt_path=kg_input_dir / "input_feature.txt",
        )

    if not keep_intermediate_files:
        cleanup_downstream_intermediates(kg_input_dir, keep_intermediate_dti=keep_intermediate_dti)

    return {
        "work_dir": kg_input_dir,
        "edge_file": kg_input_dir / edge_output_name,
        "input_feature": kg_input_dir / "input_feature.txt",
        "features_dir": kg_input_dir / "features",
        "unmatched_p": kg_input_dir / "unmatched_P.csv",
        "bad_smiles": kg_input_dir / "bad_smiles_log.txt",
    }


def build_biolink_features(
    mode: str = DEFAULT_MODE,
    sample_id: str = "",
    input_csv: str | Path | None = None,
    work_dir: str | Path | None = None,
    run_unimol: bool = True,
    run_prott5: bool = True,
    run_chembert: bool = True,
    run_e_feature_expansion: bool = True,
    run_clean: bool = True,
    run_final_merge: bool = True,
    keep_intermediate_files: bool = False,
    **kwargs: Any,
) -> dict[str, Path]:
    """Notebook-friendly wrapper for BioLink feature preparation."""
    return run_downstream_feature_pipeline(
        mode=mode,
        sample_id=sample_id,
        downstream_input_csv=Path(input_csv) if input_csv is not None else None,
        kg_input_dir=Path(work_dir) if work_dir is not None else None,
        keep_intermediate_files=keep_intermediate_files,
        skip_unimol=not run_unimol,
        skip_prott5=not run_prott5,
        skip_chembert=not run_chembert,
        skip_e_feature_expansion=not run_e_feature_expansion,
        skip_clean=not run_clean,
        skip_final_merge=not run_final_merge,
        **kwargs,
    )


def _as_path(value: str) -> Path:
    return Path(value).expanduser().resolve()


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build downstream BioLink KG feature inputs without modifying existing project code."
    )
    parser.add_argument("--mode", choices=["downstream", "pre"], default=DEFAULT_MODE)
    parser.add_argument("--id", dest="sample_id", default="")
    parser.add_argument("--input-csv", "--downstream-input", dest="downstream_input_csv", type=_as_path, default=None)
    parser.add_argument("--uniprot-xlsx", type=_as_path, default=DEFAULT_UNIPROT_XLSX)
    parser.add_argument("--kg-input-dir", "--downstream-dir", dest="kg_input_dir", type=_as_path, default=None)
    parser.add_argument("--chembert-model-path", type=_as_path, default=DEFAULT_CHEMBERT_DIR)
    parser.add_argument("--unimol-model-dir", type=_as_path, default=DEFAULT_UNIMOL_DIR)
    parser.add_argument("--prott5-model-path", type=_as_path, default=DEFAULT_PROTT5_DIR)
    parser.add_argument("--clean-app-dir", type=_as_path, default=DEFAULT_CLEAN_APP_DIR)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--chembert-device", default="cuda:0")
    parser.add_argument("--chembert-num-workers", type=int, default=4)
    parser.add_argument("--unimol-batch-size", type=int, default=128)
    parser.add_argument("--unimol-repair-batch-size", type=int, default=32)
    parser.add_argument("--prott5-batch-size", type=int, default=1)
    parser.add_argument("--prott5-device", default="cuda:0")
    parser.add_argument("--prott5-max-length", type=int, default=1024)
    parser.add_argument("--clean-train-data", default="split100")
    parser.add_argument("--clean-device", default="cuda:0")
    parser.add_argument("--e-feature-required-dim", type=int, default=1024)
    parser.add_argument("--keep-intermediate-dti", action="store_true")
    parser.add_argument("--keep-intermediate-files", action="store_true")
    parser.add_argument("--skip-unimol", action="store_true")
    parser.add_argument("--skip-prott5", action="store_true")
    parser.add_argument("--skip-chembert", action="store_true")
    parser.add_argument("--skip-e-feature-expansion", action="store_true")
    parser.add_argument("--skip-clean", action="store_true")
    parser.add_argument("--skip-final-merge", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    run_downstream_feature_pipeline(
        mode=args.mode,
        sample_id=args.sample_id,
        downstream_input_csv=args.downstream_input_csv,
        uniprot_xlsx=args.uniprot_xlsx,
        kg_input_dir=args.kg_input_dir,
        chembert_model_path=args.chembert_model_path,
        unimol_model_dir=args.unimol_model_dir,
        prott5_model_path=args.prott5_model_path,
        clean_app_dir=args.clean_app_dir,
        batch_size=args.batch_size,
        max_length=args.max_length,
        chembert_device=args.chembert_device,
        chembert_num_workers=args.chembert_num_workers,
        unimol_batch_size=args.unimol_batch_size,
        unimol_repair_batch_size=args.unimol_repair_batch_size,
        prott5_batch_size=args.prott5_batch_size,
        prott5_device=args.prott5_device,
        prott5_max_length=args.prott5_max_length,
        clean_train_data=args.clean_train_data,
        clean_device=args.clean_device,
        e_feature_required_dim=args.e_feature_required_dim,
        keep_intermediate_dti=args.keep_intermediate_dti,
        keep_intermediate_files=args.keep_intermediate_files,
        skip_unimol=args.skip_unimol,
        skip_prott5=args.skip_prott5,
        skip_chembert=args.skip_chembert,
        skip_e_feature_expansion=args.skip_e_feature_expansion,
        skip_clean=args.skip_clean,
        skip_final_merge=args.skip_final_merge,
    )


if __name__ == "__main__":
    main()
