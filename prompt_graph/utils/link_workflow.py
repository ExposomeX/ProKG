import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def ensure_negative_sample(
    sample_path,
    mode,
    sample_size,
    hard_per_iter,
    max_iters,
    *,
    diversity_alpha=0.25,
    force_rebuild=False,
    input_csv="EPInet_input.csv",
):
    """Generate one labelled edge file unless a valid cache is retained."""
    from prompt_graph.data import generate_EPInet_dataset

    sample_path = Path(sample_path)
    if sample_path.exists() and not force_rebuild:
        return sample_path

    generate_EPInet_dataset(
        data_root=str(sample_path.parent.parent),
        output_file=sample_path.name,
        input_csv=input_csv,
        overwrite_data=True,
        negative_ratio=1.0,
        sample_size=sample_size,
        mode=mode,
        hard_per_iter=hard_per_iter,
        max_iters=max_iters,
        diversity_alpha=diversity_alpha,
    )
    if not sample_path.exists():
        raise FileNotFoundError(f"Failed to generate sample file: {sample_path}")
    return sample_path


def load_or_build_induced_graphs(
    sample_path,
    cache_path,
    *,
    dataset_name,
    file_identifier="",
    force_rebuild=False,
    smallest_size=30,
    largest_size=60,
):
    """Load an induced-graph cache or generate it with the requested size."""
    from prompt_graph.data import induced_graphs_from_file, load4node

    sample_path = Path(sample_path)
    cache_path = Path(cache_path)
    if cache_path.exists() and not force_rebuild:
        with cache_path.open("rb") as file:
            graphs = pickle.load(file)
        print(f"Loaded {len(graphs)} induced graphs from {cache_path}")
        return graphs

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    graph_data, _, _ = load4node(dataset_name)
    graphs = induced_graphs_from_file(
        graph_data.to("cpu"),
        str(sample_path),
        str(cache_path.parent),
        device="cpu",
        smallest_size=smallest_size,
        largest_size=largest_size,
        file_identifier=file_identifier,
    )

    generated_name = (
        f"{file_identifier}_induced_graphs_edges_"
        f"min{smallest_size}_max{largest_size}.pkl"
        if file_identifier
        else (
            f"induced_graphs_edges_min{smallest_size}_"
            f"max{largest_size}.pkl"
        )
    )
    generated_path = cache_path.parent / generated_name
    if generated_path.resolve() != cache_path.resolve():
        generated_path.replace(cache_path)
    return graphs


def create_link_task(
    config,
    task_data,
    task_input_dim,
    graphs_list,
    downstream_mode,
    sample_file,
):
    """Create LinkTask using one shared experiment configuration."""
    from prompt_graph.tasker import LinkTask

    if config.downstream_task != "LinkTask":
        raise ValueError(f"Unsupported task: {config.downstream_task}")
    return LinkTask(
        pre_train_model_path=config.pre_train_model_path,
        dataset_name=config.dataset_name,
        num_layer=config.num_layer,
        gnn_type=config.gnn_type,
        hid_dim=config.hid_dim,
        prompt_type=config.prompt_type,
        epochs=config.epochs,
        shot_num=config.shot_num,
        device=config.device,
        lr=config.lr,
        wd=config.decay,
        batch_size=config.batch_size,
        downstream=downstream_mode,
        data=task_data,
        input_dim=task_input_dim,
        output_dim=2,
        task_num=config.task_num,
        graphs_list=graphs_list,
        train_mode=config.train_mode,
        sample_file=Path(sample_file).name,
    )


def run_link_task(tasker, label):
    """Run one five-fold task and return aggregate and fold metrics."""
    (
        mean_best,
        accuracy,
        accuracy_std,
        f1,
        f1_std,
        auroc,
        auroc_std,
        auprc,
        auprc_std,
        fold_accuracies,
        fold_f1s,
        fold_aurocs,
        fold_auprcs,
    ) = tasker.run()
    result = {
        "mean_best": mean_best,
        "accuracy": accuracy,
        "accuracy_std": accuracy_std,
        "f1": f1,
        "f1_std": f1_std,
        "auroc": auroc,
        "auroc_std": auroc_std,
        "auprc": auprc,
        "auprc_std": auprc_std,
        "fold_accuracies": fold_accuracies,
        "fold_f1s": fold_f1s,
        "fold_aurocs": fold_aurocs,
        "fold_auprcs": fold_auprcs,
    }
    print(f"{label} Accuracy: {accuracy:.4f}±{accuracy_std:.4f}")
    print(f"{label} F1: {f1:.4f}±{f1_std:.4f}")
    print(f"{label} AUROC: {auroc:.4f}±{auroc_std:.4f}")
    print(f"{label} AUPRC: {auprc:.4f}±{auprc_std:.4f}")
    return result


def copy_fold_models(source_dir, target_dir, task_num=5):
    """Copy fold checkpoints without deleting the source files."""
    source_dir = Path(source_dir)
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    for fold in range(1, task_num + 1):
        source_model = source_dir / f"task_{fold}_model.pt"
        if not source_model.exists():
            raise FileNotFoundError(f"Missing fold checkpoint: {source_model}")
        shutil.copy2(source_model, target_dir / source_model.name)


def copy_split_directory(source_dir, target_dir):
    """Copy a fold-split directory for later evaluation."""
    source_dir = Path(source_dir)
    target_dir = Path(target_dir)
    if not source_dir.exists():
        raise FileNotFoundError(f"Missing split directory: {source_dir}")
    shutil.copytree(source_dir, target_dir, dirs_exist_ok=True)


def prepare_negative_mode_asset(
    *,
    mode,
    config,
    task_data,
    task_input_dim,
    downstream_dir,
    induced_graph_dir,
    model_root,
    base_model_dir,
    base_split_dir,
    train_model,
):
    """Prepare one negative mode and optionally train its fold checkpoints."""
    suffix = f"_mode{mode}"
    downstream_dir = Path(downstream_dir)
    induced_graph_dir = Path(induced_graph_dir)
    model_root = Path(model_root)
    base_model_dir = Path(base_model_dir)
    base_split_dir = Path(base_split_dir)
    sample_path = downstream_dir / f"EPInet_sample{suffix}.txt"
    graph_path = (
        induced_graph_dir
        / f"induced_graphs_edges_min30_max60{suffix}.pkl"
    )
    split_dir = base_split_dir.parent / f"{base_split_dir.name}{suffix}"
    model_dir = model_root / f"{config.prompt_type}{suffix}"

    ensure_negative_sample(
        sample_path=sample_path,
        mode=mode,
        sample_size=config.negative_sample_size,
        hard_per_iter=config.negative_hard_per_iter,
        max_iters=config.negative_max_iters,
        diversity_alpha=config.diversity_alpha,
        force_rebuild=config.force_rebuild_samples,
    )
    mode_graphs = load_or_build_induced_graphs(
        sample_path,
        graph_path,
        dataset_name=config.dataset_name,
        file_identifier=f"mode{mode}",
        force_rebuild=config.force_rebuild_graphs,
    )

    metrics = None
    if train_model:
        mode_tasker = create_link_task(
            config=config,
            task_data=task_data,
            task_input_dim=task_input_dim,
            graphs_list=mode_graphs,
            downstream_mode="all_data",
            sample_file=sample_path,
        )
        metrics = run_link_task(mode_tasker, label=mode.upper())
        copy_fold_models(
            base_model_dir,
            model_dir,
            task_num=config.task_num,
        )
        copy_split_directory(base_split_dir, split_dir)
    else:
        missing_models = [
            model_dir / f"task_{fold}_model.pt"
            for fold in range(1, config.task_num + 1)
            if not (model_dir / f"task_{fold}_model.pt").exists()
        ]
        if missing_models or not split_dir.exists():
            raise FileNotFoundError(
                f"Cached assets are incomplete for mode={mode}. "
                f"Missing models: {missing_models}; split directory: {split_dir}"
            )

    return {
        "sample_path": sample_path,
        "graph_path": graph_path,
        "graphs": mode_graphs,
        "split_dir": split_dir,
        "model_dir": model_dir,
        "metrics": metrics,
    }


def prepare_prediction_data(
    *,
    prediction_id,
    data_root,
    pre_dir,
    induced_graph_dir,
    dataset_name,
    training_sample_size,
    train_mode,
    similarity_top_percent,
    force_rebuild_graphs=False,
):
    """Reuse complete feature/graph caches or build only missing prediction assets."""
    from prompt_graph.data import generate_pretrain_dataset
    from prompt_graph.feature import build_biolink_features

    data_root = Path(data_root)
    pre_dir = Path(pre_dir)
    induced_graph_dir = Path(induced_graph_dir)
    expected_input_path = pre_dir / f"input_sample_{prediction_id}.csv"
    feature_artifacts = (
        expected_input_path,
        pre_dir / "input_feature.txt",
    )
    missing_feature_artifacts = [
        path for path in feature_artifacts if not path.exists()
    ]
    if not missing_feature_artifacts:
        input_path = expected_input_path
        print("Prediction feature artifacts already exist; generation skipped:")
        for path in feature_artifacts:
            print(f"  {path}")
    else:
        print(
            "Generating prediction features; missing artifacts: "
            f"{missing_feature_artifacts}"
        )
        feature_result = build_biolink_features(
            mode="pre",
            sample_id=prediction_id,
        )
        input_path = Path(feature_result["edge_file"])
        if input_path.resolve() != expected_input_path.resolve():
            raise ValueError(
                f"Unexpected prediction input path: {input_path}; "
                f"expected {expected_input_path}"
            )
        missing_after_generation = [
            path for path in feature_artifacts if not path.exists()
        ]
        if missing_after_generation:
            raise FileNotFoundError(
                "Prediction feature generation completed with missing artifacts: "
                f"{missing_after_generation}"
            )

    test_path = pre_dir / f"test_sample_{prediction_id}.txt"
    if test_path.exists():
        print(f"Using existing prediction samples: {test_path}")
    else:
        generate_pretrain_dataset(
            data_root=str(data_root),
            sample_size=training_sample_size,
            overwrite_data=True,
            train_mode=train_mode,
            similarity_top_percent=similarity_top_percent,
            input_samples_file=input_path.name,
            test_samples_file=test_path.name,
        )

    graph_path = (
        induced_graph_dir
        / "test"
        / f"{prediction_id}_induced_graphs_edges_min30_max60.pkl"
    )
    graphs = load_or_build_induced_graphs(
        test_path,
        graph_path,
        dataset_name=dataset_name,
        file_identifier=prediction_id,
        force_rebuild=force_rebuild_graphs,
    )
    expected_count = sum(
        bool(line.strip())
        for line in test_path.read_text(encoding="utf-8").splitlines()
    )
    if len(graphs) != expected_count:
        raise ValueError(
            f"Prediction graph count mismatch: {len(graphs)} graphs for "
            f"{expected_count} input samples"
        )
    return input_path, test_path, graph_path, graphs


def predict_five_folds(
    *,
    tasker,
    graphs,
    input_path,
    model_dir,
    output_dir,
    sample_id,
    task_num=5,
    batch_size=32,
):
    """Run fold checkpoints and save fold-level and averaged predictions."""
    model_dir = Path(model_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_outputs = {}
    reference_labels = None

    for fold in range(1, task_num + 1):
        model_path = model_dir / f"task_{fold}_model.pt"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing fold {fold} model: {model_path}")
        (
            accuracy,
            f1,
            auroc,
            auprc,
            _indices,
            probabilities,
            predictions,
            labels,
            average_loss,
            uncertainties,
        ) = tasker.predict(
            str(model_path),
            graphs,
            batch_size=batch_size,
        )

        probabilities = np.asarray(probabilities).reshape(-1)
        predictions = np.asarray(predictions).reshape(-1)
        labels = np.asarray(labels).reshape(-1)
        uncertainties = np.asarray(uncertainties).reshape(-1)
        lengths = {
            len(probabilities),
            len(predictions),
            len(labels),
            len(uncertainties),
        }
        if len(lengths) != 1:
            raise ValueError(f"Fold {fold} returned inconsistent lengths")
        if reference_labels is None:
            reference_labels = labels
        elif not np.array_equal(reference_labels, labels):
            raise ValueError(f"Fold {fold} returned labels in a different order")

        fold_outputs[fold] = {
            "probs": probabilities,
            "preds": predictions,
            "uncertainties": uncertainties,
        }
        print(
            f"Fold {fold}: ACC={accuracy:.4f}, F1={f1:.4f}, "
            f"AUROC={auroc:.4f}, AUPRC={auprc:.4f}, loss={average_loss:.6f}"
        )

    result_columns = {"labels": reference_labels}
    for fold, output in fold_outputs.items():
        result_columns[f"fold{fold}_probs"] = output["probs"]
        result_columns[f"fold{fold}_preds"] = output["preds"]
        result_columns[f"fold{fold}_uncertainties"] = output["uncertainties"]

    probability_matrix = np.stack(
        [fold_outputs[fold]["probs"] for fold in range(1, task_num + 1)]
    )
    uncertainty_matrix = np.stack(
        [
            fold_outputs[fold]["uncertainties"]
            for fold in range(1, task_num + 1)
        ]
    )
    result_columns["avg_probs"] = probability_matrix.mean(axis=0)
    result_columns["avg_preds"] = (
        result_columns["avg_probs"] > 0.5
    ).astype(int)
    result_columns["avg_uncertainties"] = uncertainty_matrix.mean(axis=0)

    results_df = pd.DataFrame(result_columns)
    input_path = Path(input_path)
    input_df = pd.read_csv(input_path)
    if len(input_df) != len(results_df):
        raise ValueError(
            f"Input/result mismatch: {len(input_df)} inputs and "
            f"{len(results_df)} predictions"
        )

    results_path = output_dir / f"results_{sample_id}.csv"
    merged_path = output_dir / f"merged_results_{sample_id}.csv"
    with_ids_path = output_dir / f"merged_results_with_ids_{sample_id}.csv"
    results_df.to_csv(results_path, index=False)

    merged_df = pd.concat(
        [input_df.reset_index(drop=True), results_df.reset_index(drop=True)],
        axis=1,
    )
    merged_df.to_csv(merged_path, index=False)
    if not {"E", "P"}.issubset(merged_df.columns):
        raise ValueError(f"{input_path} must contain E and P columns")
    with_ids_df = merged_df.copy()
    with_ids_df["src_id"] = with_ids_df["E"].astype(str)
    with_ids_df["tar_id"] = with_ids_df["P"].astype(str)
    with_ids_df.to_csv(with_ids_path, index=False)
    return {
        "results": results_path,
        "merged": merged_path,
        "with_ids": with_ids_path,
        "dataframe": with_ids_df,
    }


def read_prediction_pairs(sample_file):
    """Read the first two columns of a headerless edge file as E and P."""
    samples = pd.read_csv(
        sample_file,
        sep=r"\s+",
        header=None,
        names=["E", "P"],
        usecols=[0, 1],
    )
    samples["E"] = samples["E"].astype(str)
    samples["P"] = samples["P"].astype(str)
    duplicates = samples.duplicated(["E", "P"], keep=False)
    if duplicates.any():
        duplicate_pairs = (
            samples.loc[duplicates, ["E", "P"]]
            .drop_duplicates()
            .head(20)
            .to_dict("records")
        )
        raise ValueError(
            "E/P-only attention filenames require unique pairs. "
            f"Duplicates: {duplicate_pairs}"
        )
    return samples


def generate_attention_weights(
    *,
    tasker,
    graphs,
    sample_file,
    model_dir,
    attention_root,
    prediction_id,
    task_num=5,
    batch_size=32,
):
    """Generate missing C2P and P2C weights without replacing existing files."""
    samples = read_prediction_pairs(sample_file)
    if len(samples) != len(graphs):
        raise ValueError(
            f"Prediction sample/graph mismatch: {len(samples)} rows and "
            f"{len(graphs)} graphs"
        )

    model_dir = Path(model_dir)
    attention_root = Path(attention_root)
    source_ids = samples["E"].tolist()
    target_ids = samples["P"].tolist()
    manifest_records = []
    attention_root.mkdir(parents=True, exist_ok=True)

    for fold in range(1, task_num + 1):
        model_path = model_dir / f"task_{fold}_model.pt"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing fold {fold} model: {model_path}")
        fold_dir = attention_root / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        expected_files = {}
        pending_positions = []
        for position, sample in samples.iterrows():
            prefix = f"Attn_Src{sample['E']}_Tar{sample['P']}"
            c2p_path = fold_dir / f"{prefix}_C2P.pt"
            p2c_path = fold_dir / f"{prefix}_P2C.pt"
            expected_files[position] = {
                "c2p": c2p_path,
                "p2c": p2c_path,
                "c2p_preexisting": c2p_path.exists(),
                "p2c_preexisting": p2c_path.exists(),
            }
            if not c2p_path.exists() or not p2c_path.exists():
                pending_positions.append(position)

        if pending_positions:
            tasker.extract_attention_weights(
                model_path=str(model_path),
                graphs_list_pre=[graphs[index] for index in pending_positions],
                target_src_idx=[source_ids[index] for index in pending_positions],
                target_tar_idx=[target_ids[index] for index in pending_positions],
                save_dir=str(fold_dir),
                batch_size=batch_size,
                use_test_preprocess=True,
                overwrite=False,
            )
        else:
            print(f"Fold {fold}: all attention weights already exist")

        missing_positions = [
            position
            for position, paths in expected_files.items()
            if not paths["c2p"].exists() or not paths["p2c"].exists()
        ]
        if missing_positions:
            raise RuntimeError(
                f"Fold {fold} is missing weights for samples: "
                f"{missing_positions[:20]}"
            )

        for position, sample in samples.iterrows():
            paths = expected_files[position]
            manifest_records.append(
                {
                    "fold": fold,
                    "E": sample["E"],
                    "P": sample["P"],
                    "C2P_path": str(paths["c2p"]),
                    "P2C_path": str(paths["p2c"]),
                    "C2P_preexisting": paths["c2p_preexisting"],
                    "P2C_preexisting": paths["p2c_preexisting"],
                }
            )

    manifest_path = attention_root / f"attention_manifest_{prediction_id}.csv"
    manifest = pd.DataFrame(manifest_records).sort_values(["fold", "E", "P"])
    manifest.to_csv(manifest_path, index=False)
    print(f"Attention manifest: {manifest_path}")
    return samples, manifest
