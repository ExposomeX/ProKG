import copy
import os
import random
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from torch_geometric.loader import DataLoader

from prompt_graph.data import (
    GraphDataset,
    edge_sample_and_save,
    edge_sample_and_save_by_k,
    load4node,
)
from prompt_graph.evaluation import GNNLinkEva, GPFEva, ZeroShotEva
from prompt_graph.utils import (
    FeatureFusion,
    edl_mse_loss,
    preprocess_features,
    preprocess_features_test,
    softplus_evidence,
)

from .task import BaseTask

warnings.filterwarnings("ignore")


class _RLTeacher:
    """A compact Q-learning teacher for non-stationary curriculum selection.

    The teacher never participates in link prediction.  It observes validation
    feedback from the student, selects a negative-sampling recipe for the next
    training window, and learns which choices improve long-term performance.
    """

    def __init__(
        self,
        num_levels,
        seed,
        probability_floor=0.15,
        focus_probability=0.60,
        learning_rate=0.25,
        discount=0.80,
        exploration_start=0.30,
        exploration_end=0.10,
    ):
        self.num_levels = num_levels
        self.balance_action = num_levels
        self.probability_floor = probability_floor
        self.focus_probability = focus_probability
        self.learning_rate = learning_rate
        self.discount = discount
        self.exploration_start = exploration_start
        self.exploration_end = exploration_end
        self.rng = random.Random(seed)
        self.q_table = {}
        self.decision_step = 0
        self.last_focus_step = np.zeros(num_levels, dtype=int)

    def _q_values(self, state):
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.num_levels + 1, dtype=float)
        return self.q_table[state]

    @staticmethod
    def _normalise(values):
        values = np.asarray(values, dtype=float)
        if not len(values):
            return values
        values = np.maximum(values, 0.0)
        maximum = float(values.max())
        return values / maximum if maximum > 1e-12 else np.zeros_like(values)

    def observe_state(
        self,
        competences,
        metric_history,
        historical_best,
        training_progress,
    ):
        """Convert student feedback into a small, stable observable state."""
        competences = np.asarray(competences, dtype=float)
        seen = len(competences)
        slopes = np.zeros(seen, dtype=float)

        for level_idx in range(seen):
            recent = metric_history[level_idx][-5:]
            if len(recent) >= 2:
                x_axis = np.arange(len(recent), dtype=float)
                slopes[level_idx] = float(np.polyfit(x_axis, recent, 1)[0])

        positive_progress = np.maximum(slopes, 0.0)
        forgetting = np.maximum(
            0.0,
            np.asarray(historical_best[:seen], dtype=float) - competences - 0.005,
        )
        weakness = np.maximum(0.0, float(competences.mean()) - competences)
        staleness = np.maximum(
            0.0,
            self.decision_step - self.last_focus_step[:seen],
        )

        priority = (
            0.35 * self._normalise(positive_progress)
            + 0.35 * self._normalise(forgetting)
            + 0.20 * self._normalise(weakness)
            + 0.10 * self._normalise(staleness)
        )

        no_level = self.num_levels
        weakest_level = int(np.argmin(competences))
        learning_level = (
            int(np.argmax(positive_progress))
            if float(positive_progress.max()) > 1e-4
            else no_level
        )
        forgetting_level = (
            int(np.argmax(forgetting))
            if float(forgetting.max()) > 1e-4
            else no_level
        )
        phase = min(2, int(np.clip(training_progress, 0.0, 0.999999) * 3))
        state = (
            seen,
            weakest_level,
            learning_level,
            forgetting_level,
            phase,
        )
        signals = {
            "slopes": slopes,
            "forgetting": forgetting,
            "weakness": weakness,
            "priority": priority,
        }
        return state, signals

    def available_actions(self, seen):
        if seen <= 1:
            return [self.balance_action]
        return list(range(seen)) + [self.balance_action]

    def select_action(self, state, priority, training_progress):
        """Choose a focus level or balanced replay with epsilon-greedy RL."""
        seen = state[0]
        available = self.available_actions(seen)
        epsilon = self.exploration_start + (
            self.exploration_end - self.exploration_start
        ) * float(np.clip(training_progress, 0.0, 1.0))

        q_values = self._q_values(state)
        scores = q_values.copy()
        scores[:seen] += 0.10 * np.asarray(priority[:seen], dtype=float)

        if len(available) == 1 or self.rng.random() < epsilon:
            action = self.rng.choice(available)
        else:
            best_score = max(float(scores[action]) for action in available)
            best_actions = [
                action
                for action in available
                if abs(float(scores[action]) - best_score) <= 1e-12
            ]
            action = self.rng.choice(best_actions)

        self.decision_step += 1
        if action < seen:
            self.last_focus_step[action] = self.decision_step
        return action, epsilon

    def update(self, state, action, reward, next_state, terminal=False):
        """Apply a one-step Q-learning update from delayed student feedback."""
        q_values = self._q_values(state)
        if terminal:
            target = reward
        else:
            next_values = self._q_values(next_state)
            next_actions = self.available_actions(next_state[0])
            target = reward + self.discount * max(
                float(next_values[next_action]) for next_action in next_actions
            )
        q_values[action] += self.learning_rate * (target - q_values[action])

    def action_probabilities(self, seen, action):
        """Translate an RL action into a safe negative-sampling distribution."""
        if seen <= 1 or action == self.balance_action:
            return np.full(seen, 1.0 / seen, dtype=float)

        focus = min(
            self.focus_probability,
            1.0 - self.probability_floor * (seen - 1),
        )
        probabilities = np.full(seen, (1.0 - focus) / (seen - 1), dtype=float)
        probabilities[action] = focus
        return probabilities / probabilities.sum()

    def action_name(self, action):
        if action == self.balance_action:
            return "Balanced"
        default_names = ["Easy", "Medium", "Hard"]
        if action < len(default_names):
            return f"Focus-{default_names[action]}"
        return f"Focus-Level-{action + 1}"


class LinkTask(BaseTask):
    def __init__(
        self,
        data,
        input_dim,
        output_dim=2,
        task_num=5,
        train_mode=None,
        graphs_list=None,
        downstream=None,
        sample_file="EPInet_sample.txt",
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.task_type = "LinkTask"
        self.downstream = downstream
        self.sample_file = sample_file
        self.task_num = task_num
        self.train_mode = train_mode
        self.data = data
        if self.dataset_name == "ogbn-arxiv":
            self.data.y = self.data.y.squeeze()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.graphs_list = graphs_list
        self.src_non_zero_mask = None
        self.tar_non_zero_mask = None
        self.src_input_dim = None
        self.tar_input_dim = None
        self.src_lm_input_dim = None
        self.tar_lm_input_dim = None

        self.hid_dim = kwargs.get("hid_dim", 128)

        if self.downstream == "few_shot":
            self.create_few_data_folder()
        self.create_data_folder()
        self.model_save_dir = (
            f"./Experiment/models/{self.dataset_name}/{self.prompt_type}"
        )
        os.makedirs(self.model_save_dir, exist_ok=True)

    def save_trained_model(self, task_id, gnn_state, prompt_state, answering_state):
        """
        Save the trained model to the configured path.
        Args:
            task_id (int): Task identifier.
            gnn_state (dict): GNN state dictionary.
            prompt_state (dict): Prompt state dictionary.
            answering_state (dict): Answering-module state dictionary.
        """
        save_path = os.path.join(self.model_save_dir, f"task_{task_id}_model.pt")
        save_dict = {
            "gnn": gnn_state,
            "prompt": prompt_state,
            "answering": answering_state,
        }
        torch.save(save_dict, save_path)
        print(f"Model saved to {save_path}")

    def load_trained_model(self, task_id):
        """
        Load a trained model.
        Args:
            task_id (int): Task identifier.
        Returns:
            dict: State dictionaries for gnn, prompt, and answering.
        """
        save_path = os.path.join(self.model_save_dir, f"task_{task_id}_model.pt")
        if not os.path.exists(save_path):
            raise FileNotFoundError(f"No model found at {save_path}")
        state_dict = torch.load(save_path, map_location=self.device)
        print(f"Model loaded from {save_path}")
        return state_dict

    def create_few_data_folder(self, base_seed=42):
        k_shot_folder = (
            f"./Experiment/sample_data/Link/{self.dataset_name}/{self.shot_num}_shot"
        )
        os.makedirs(k_shot_folder, exist_ok=True)

        for i in range(1, self.task_num + 1):
            folder = os.path.join(k_shot_folder, str(i))
            file_path = f"./data/{self.dataset_name}/downstream/{self.sample_file}"
            task_seed = base_seed + i
            edge_sample_and_save_by_k(
                file_path, self.shot_num, folder, 2, seed=task_seed
            )
            print(f"{self.shot_num} shot {i} th is saved!!")

    def create_data_folder(self, base_seed=42):
        """
        Create data folders for each task and split edges with different seeds

        Args:
            base_seed (int): Base seed for generating task-specific seeds, default 42
        """
        base_folder = f"./Experiment/downstream/{self.dataset_name}"
        os.makedirs(base_folder, exist_ok=True)
        file_path = f"./data/{self.dataset_name}/downstream/{self.sample_file}"

        for i in range(1, self.task_num + 1):
            task_folder = os.path.join(base_folder, str(i))
            os.makedirs(task_folder, exist_ok=True)
            task_seed = base_seed + i
            edge_sample_and_save(
                file_path=file_path,
                folder=task_folder,
                train_ratio=0.9,
                val_ratio=0.1,
                train_mode=self.train_mode,
                seed=task_seed,
            )
            print(f"Task {i} data saved to: {task_folder} (seed: {task_seed})")

    def load_data(self):
        self.data, self.input_dim, _ = load4node(self.dataset_name)

    def train(
        self,
        train_loader,
        previous_teachers=None,
        distill_alpha=0.5,
        T=4.0,
        pos_only=True,
        epoch=0,
        total_epochs=100,
    ):
        self.gnn.eval()
        self.answering.train()
        total_loss = 0.0

        num_classes = 2

        for batch in train_loader:
            self.optimizer.zero_grad()
            batch = batch.to(self.device)

            batch_idx = torch.arange(batch.num_graphs, device=self.device)
            src_batch = batch_idx.repeat_interleave(batch.src_lm_len)
            tar_batch = batch_idx.repeat_interleave(batch.tar_lm_len)

            out = self.gnn(
                batch.x,
                batch.edge_index,
                batch.batch,
                prompt=self.prompt,
                prompt_type=self.prompt_type,
            )

            answering_out = self.answering(
                graph_emb=out,
                src_lm_feature=batch.src_lm_feature,
                src_lm_matrix=batch.src_lm_matrix,
                tar_lm_feature=batch.tar_lm_feature,
                tar_lm_matrix=batch.tar_lm_matrix,
                src_batch=src_batch,
                tar_batch=tar_batch,
            )

            if isinstance(answering_out, tuple):
                logits = answering_out[0]
            else:
                logits = answering_out

            if logits.shape[-1] != num_classes:
                raise ValueError(
                    f"EDL requires output_dim={num_classes}, but the model returned {logits.shape[-1]}. Set FeatureFusion output_dim to 2."
                )

            y_gt = batch.y.long().view(-1)
            y_one_hot = F.one_hot(y_gt, num_classes).float()

            evidence = softplus_evidence(logits)

            alpha = evidence + 1

            loss = edl_mse_loss(
                func=softplus_evidence,
                y=y_one_hot,
                alpha=alpha,
                epoch=epoch,
                total_epochs=total_epochs,
                num_classes=num_classes,
                device=self.device,
            )

            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()

        return total_loss / len(train_loader)

    def GPFTrain(
        self,
        train_loader,
        previous_teachers=None,
        distill_alpha=0.5,
        T=4.0,
        pos_only=True,
        epoch=0,
        total_epochs=100,
    ):
        self.gnn.eval()
        self.answering.train()
        self.prompt.train()

        total_loss = 0.0

        num_classes = 2

        for batch in train_loader:
            self.optimizer.zero_grad()
            batch = batch.to(self.device)

            batch_idx = torch.arange(batch.num_graphs, device=self.device)
            src_batch = batch_idx.repeat_interleave(batch.src_lm_len)
            tar_batch = batch_idx.repeat_interleave(batch.tar_lm_len)
            batch.x = self.prompt.add(batch.x)
            out = self.gnn(
                batch.x,
                batch.edge_index,
                batch.batch,
                prompt=self.prompt,
                prompt_type=self.prompt_type,
            )

            answering_out = self.answering(
                graph_emb=out,
                src_lm_feature=batch.src_lm_feature,
                src_lm_matrix=batch.src_lm_matrix,
                tar_lm_feature=batch.tar_lm_feature,
                tar_lm_matrix=batch.tar_lm_matrix,
                src_batch=src_batch,
                tar_batch=tar_batch,
            )
            if isinstance(answering_out, tuple):
                logits = answering_out[0]
            else:
                logits = answering_out

            if logits.shape[-1] != num_classes:
                raise ValueError(
                    f"EDL requires output_dim={num_classes}, but the model returned {logits.shape[-1]}. Set FeatureFusion output_dim to 2."
                )

            y_gt = batch.y.long().view(-1)
            y_one_hot = F.one_hot(y_gt, num_classes).float()

            evidence = softplus_evidence(logits)

            alpha = evidence + 1

            loss = edl_mse_loss(
                func=softplus_evidence,
                y=y_one_hot,
                alpha=alpha,
                epoch=epoch,
                total_epochs=total_epochs,
                num_classes=num_classes,
                device=self.device,
            )

            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()

        return total_loss / len(train_loader)

    def run(self):
        test_accs = []
        f1s = []
        rocs = []
        prcs = []
        batch_best_loss = []
        best_val_rocs = []
        if self.downstream == "few_shot":
            for i in range(1, self.task_num + 1):
                sample_data_folder_path = f"./Experiment/sample_data/Link/{self.dataset_name}/{self.shot_num}_shot/{i}"
                if not os.path.exists(sample_data_folder_path):
                    print(
                        f"Warning! Failed to find sample_data for shot {self.shot_num}, id {i}, path: {sample_data_folder_path}, skipping..."
                    )
                    continue

                self.initialize_gnn()
                if self.graphs_list and self.prompt_type in [
                    "GPF",
                    "GPF-plus",
                    "None",
                ]:
                    (
                        self.graphs_list,
                        self.src_input_dim,
                        self.tar_input_dim,
                        self.src_lm_input_dim,
                        self.tar_lm_input_dim,
                    ) = preprocess_features(self, self.graphs_list)
                    print(
                        f"Run: src_input_dim {self.src_input_dim}, tar_input_dim {self.tar_input_dim}"
                    )

                    self.answering = FeatureFusion(
                        hid_dim=self.hid_dim,
                        src_lm_input_dim=self.src_lm_input_dim,
                        tar_lm_input_dim=self.tar_lm_input_dim,
                        output_dim=self.output_dim,
                        unify_dim=128,
                        num_heads=8,
                    ).to(self.device)

                self.initialize_prompt()
                self.initialize_optimizer()

                idx_train = (
                    torch.load(f"{sample_data_folder_path}/train_idx.pt")
                    .type(torch.long)
                    .to(self.device)
                )
                idx_val = (
                    torch.load(f"{sample_data_folder_path}/val_idx.pt")
                    .type(torch.long)
                    .to(self.device)
                )
                idx_test = (
                    torch.load(f"{sample_data_folder_path}/test_idx.pt")
                    .type(torch.long)
                    .to(self.device)
                )

                if self.prompt_type == "GPPT":
                    node_embedding = self.gnn(self.data.x, self.data.edge_index)
                    self.prompt.weigth_init(
                        node_embedding, self.data.edge_index, self.data.y, idx_train
                    )

                if self.prompt_type in [
                    "GPF",
                    "GPF-plus",
                    "None",
                ]:
                    train_graphs = []
                    test_graphs = []
                    val_graphs = []
                    print("distinguishing the train dataset and test dataset...")
                    for graph in self.graphs_list:
                        if graph.index in idx_train:
                            train_graphs.append(graph)
                        elif graph.index in idx_test:
                            test_graphs.append(graph)
                        elif graph.index in idx_val:
                            val_graphs.append(graph)
                    print("Done!!!")

                    train_dataset = GraphDataset(train_graphs)
                    val_dataset = GraphDataset(val_graphs)
                    test_dataset = GraphDataset(test_graphs)

                    train_loader = DataLoader(
                        train_dataset, batch_size=self.batch_size, shuffle=True
                    )
                    val_loader = DataLoader(
                        val_dataset, batch_size=self.batch_size, shuffle=False
                    )
                    test_loader = DataLoader(
                        test_dataset, batch_size=self.batch_size, shuffle=False
                    )
                    print("prepare induce graph data is finished!")

                patience = 10
                best_val_roc = 0.0
                cnt_wait = 0
                best_loss = 1e9
                best_epoch = 0
                best_model_state = {
                    "gnn": None,
                    "prompt": None,
                    "answering": None,
                }

                for epoch in range(1, self.epochs):
                    t0 = time.time()
                    if self.prompt_type == "None":
                        loss = self.train(
                            train_loader, epoch=epoch, total_epochs=self.epochs
                        )
                    elif self.prompt_type in ["GPF", "GPF-plus"]:
                        loss = self.GPFTrain(
                            train_loader, epoch=epoch, total_epochs=self.epochs
                        )

                    if epoch % 2 == 0:
                        if self.prompt_type == "None":
                            val_acc, _, val_roc, _, _, _, _, _, val_loss, _ = (
                                GNNLinkEva(
                                    val_loader,
                                    self.gnn,
                                    self.answering,
                                    self.device,
                                    epoch=epoch,
                                    total_epochs=self.epochs,
                                )
                            )
                        elif self.prompt_type in ["GPF", "GPF-plus"]:
                            val_acc, _, val_roc, _, _, _, _, _, val_loss, _ = GPFEva(
                                val_loader,
                                self.gnn,
                                self.prompt,
                                self.answering,
                                self.device,
                                epoch=epoch,
                                total_epochs=self.epochs,
                            )

                        print(
                            f"Epoch {epoch}, Validation roc: {val_roc:.4f}, Best so far: {best_val_roc:.4f}"
                        )
                        if val_roc > best_val_roc:
                            best_val_roc = val_roc
                            cnt_wait = 0
                            best_epoch = epoch
                            best_model_state = {
                                "gnn": copy.deepcopy(self.gnn.state_dict()),
                                "prompt": copy.deepcopy(self.prompt.state_dict())
                                if (hasattr(self, "prompt") and self.prompt is not None)
                                else None,
                                "answering": copy.deepcopy(self.answering.state_dict()),
                            }
                            self.save_trained_model(
                                i,
                                best_model_state["gnn"],
                                best_model_state["prompt"],
                                best_model_state["answering"],
                            )
                        else:
                            cnt_wait += 1
                            if cnt_wait >= patience:
                                print("-" * 100)
                                print(
                                    f"Early stopping at epoch {epoch} (Val roc: {val_roc:.4f}, Best: {best_val_roc:.4f})"
                                )
                                break

                    if loss < best_loss:
                        best_loss = loss

                    log_info = f"Epoch {epoch:03d} | Time: {time.time() - t0:.2f}s | Loss: {loss:.4f}"
                    print(log_info)

                import math

                if not math.isnan(loss):
                    batch_best_loss.append(loss)
                    print("\nLoading best model for final testing...")
                    if best_epoch <= 0:
                        print(
                            "\nUsing final model for testing (best model in first 20 epochs: epoch {})...".format(
                                best_epoch
                            )
                        )

                    else:
                        print(
                            "\nLoading best model for final testing (best model at epoch {})...".format(
                                best_epoch
                            )
                        )
                        best_model_state = self.load_trained_model(i)
                        self.gnn.load_state_dict(best_model_state["gnn"])
                        if best_model_state["prompt"]:
                            self.prompt.load_state_dict(best_model_state["prompt"])
                        self.answering.load_state_dict(best_model_state["answering"])

                    if self.prompt_type == "None":
                        (
                            test_acc,
                            f1,
                            roc,
                            prc,
                            indices,
                            probs,
                            preds,
                            labels,
                            test_loss,
                            test_uncertainty,
                        ) = GNNLinkEva(
                            val_loader,
                            self.gnn,
                            self.answering,
                            self.device,
                            epoch=epoch,
                            total_epochs=self.epochs,
                        )
                    elif self.prompt_type in ["GPF", "GPF-plus"]:
                        (
                            test_acc,
                            f1,
                            roc,
                            prc,
                            indices,
                            probs,
                            preds,
                            labels,
                            test_loss,
                            test_uncertainty,
                        ) = GPFEva(
                            test_loader,
                            self.gnn,
                            self.prompt,
                            self.answering,
                            self.device,
                            epoch=self.epochs,
                            total_epochs=self.epochs,
                        )

                    print(
                        f"Final True Accuracy: {test_acc:.4f} | Macro F1 Score: {f1:.4f} | AUROC: {roc:.4f} | AUPRC: {prc:.4f}"
                    )
                    print("best_loss", batch_best_loss)

                    test_accs.append(test_acc)
                    f1s.append(f1)
                    rocs.append(roc)
                    prcs.append(prc)
        elif self.downstream == "zero_shot":
            test_accs, f1s, rocs, prcs = [], [], [], []

            for i in range(1, self.task_num + 1):
                sample_data_folder_path = (
                    f"./Experiment/downstream/{self.dataset_name}/{i}"
                )

                if not os.path.exists(sample_data_folder_path):
                    print(
                        f"Warning! Path not found: {sample_data_folder_path}, skipping..."
                    )
                    continue

                self.initialize_gnn()

                if self.graphs_list:
                    self.graphs_list, _, _, _, _ = preprocess_features(
                        self, self.graphs_list
                    )

                    idx_train = (
                        torch.load(f"{sample_data_folder_path}/train_idx.pt")
                        .type(torch.long)
                        .to(self.device)
                    )
                    idx_val = (
                        torch.load(f"{sample_data_folder_path}/val_idx.pt")
                        .type(torch.long)
                        .to(self.device)
                    )
                    idx_test = (
                        torch.load(f"{sample_data_folder_path}/test_idx.pt")
                        .type(torch.long)
                        .to(self.device)
                    )

                    train_graphs = []
                    test_graphs = []
                    val_graphs = []

                    for graph in self.graphs_list:
                        if graph.index in idx_train:
                            train_graphs.append(graph)
                        elif graph.index in idx_test:
                            test_graphs.append(graph)
                        elif graph.index in idx_val:
                            val_graphs.append(graph)

                    train_loader = DataLoader(
                        train_graphs, batch_size=self.batch_size, shuffle=False
                    )
                    val_loader = DataLoader(
                        val_graphs, batch_size=self.batch_size, shuffle=False
                    )
                    test_loader = DataLoader(
                        test_graphs, batch_size=self.batch_size, shuffle=False
                    )

                    print(f"Task {i}: Zero-shot evaluation start...")

                    (
                        t_acc,
                        t_f1,
                        t_roc,
                        t_prc,
                        t_probs,
                        t_labels,
                        t_src,
                        t_tar,
                        t_src_emb,
                        t_tar_emb,
                    ) = ZeroShotEva(train_loader, self.gnn, self.device)

                    (
                        v_acc,
                        v_f1,
                        v_roc,
                        v_prc,
                        v_probs,
                        v_labels,
                        v_src,
                        v_tar,
                        v_src_emb,
                        v_tar_emb,
                    ) = ZeroShotEva(val_loader, self.gnn, self.device)

                    (
                        te_acc,
                        te_f1,
                        te_roc,
                        te_prc,
                        te_probs,
                        te_labels,
                        te_src,
                        te_tar,
                        te_src_emb,
                        te_tar_emb,
                    ) = ZeroShotEva(test_loader, self.gnn, self.device)

                    total_probs = np.concatenate([t_probs, v_probs, te_probs])
                    total_labels = np.concatenate([t_labels, v_labels, te_labels])

                    total_src_ids = np.concatenate([t_src, v_src, te_src])
                    total_tar_ids = np.concatenate([t_tar, v_tar, te_tar])

                    total_src_embs = np.concatenate([t_src_emb, v_src_emb, te_src_emb])
                    total_tar_embs = np.concatenate([t_tar_emb, v_tar_emb, te_tar_emb])

                    split_tags = (
                        ["train"] * len(t_probs)
                        + ["val"] * len(v_probs)
                        + ["test"] * len(te_probs)
                    )

                    total_preds = (total_probs > 0.5).astype(int)

                    try:
                        if len(np.unique(total_labels)) > 1:
                            total_roc = roc_auc_score(total_labels, total_probs)
                            total_prc = average_precision_score(
                                total_labels, total_probs
                            )
                        else:
                            total_roc, total_prc = 0.5, 0.0
                    except ValueError:
                        total_roc, total_prc = 0.5, 0.0

                    total_acc = accuracy_score(total_labels, total_preds)
                    total_f1 = f1_score(total_labels, total_preds, average="macro")

                    print(
                        f"  [Task {i} Summary] ACC: {total_acc:.4f} | F1: {total_f1:.4f} | AUC: {total_roc:.4f}"
                    )

                    test_accs.append(total_acc)
                    f1s.append(total_f1)
                    rocs.append(total_roc)
                    prcs.append(total_prc)

                    save_folder = f"./Experiment/features/{self.dataset_name}/{i}"
                    if not os.path.exists(save_folder):
                        os.makedirs(save_folder)

                    save_folder = f"./Experiment/features/{self.dataset_name}/{i}"
                    if not os.path.exists(save_folder):
                        os.makedirs(save_folder)

                    df_res = pd.DataFrame(
                        {
                            "E": total_src_ids,
                            "P": total_tar_ids,
                            "probs": total_probs,
                            "preds": total_preds,
                            "labels": total_labels,
                            "split": split_tags,
                        }
                    )

                    merged_data = {
                        "metadata": df_res,
                        "src_embs": torch.tensor(total_src_embs),
                        "tar_embs": torch.tensor(total_tar_embs),
                    }

                    merged_path = os.path.join(
                        save_folder, "merged_results_and_embs.pt"
                    )
                    torch.save(merged_data, merged_path)

                    print(f"  -> All data merged and saved to: {merged_path}")
                    print(
                        f"     (Contains: metadata [{len(df_res)} rows] + embeddings)"
                    )

        elif self.downstream == "all_data":
            for i in range(1, self.task_num + 1):
                sample_data_folder_path = (
                    f"./Experiment/downstream/{self.dataset_name}/{i}"
                )
                self.initialize_gnn()
                if self.graphs_list and self.prompt_type in [
                    "GPF",
                    "GPF-plus",
                    "None",
                ]:
                    (
                        self.graphs_list,
                        self.src_input_dim,
                        self.tar_input_dim,
                        self.src_lm_input_dim,
                        self.tar_lm_input_dim,
                    ) = preprocess_features(self, self.graphs_list)

                    print(
                        f"Run: src_input_dim {self.src_lm_input_dim}, tar_input_dim {self.tar_lm_input_dim}"
                    )

                    self.answering = FeatureFusion(
                        hid_dim=self.hid_dim,
                        src_lm_input_dim=self.src_lm_input_dim,
                        tar_lm_input_dim=self.tar_lm_input_dim,
                        output_dim=self.output_dim,
                        unify_dim=128,
                        num_heads=8,
                    ).to(self.device)

                self.initialize_prompt()
                self.initialize_optimizer()

                idx_train = (
                    torch.load(f"{sample_data_folder_path}/train_idx.pt")
                    .type(torch.long)
                    .to(self.device)
                )
                idx_val = (
                    torch.load(f"{sample_data_folder_path}/val_idx.pt")
                    .type(torch.long)
                    .to(self.device)
                )
                idx_test = (
                    torch.load(f"{sample_data_folder_path}/test_idx.pt")
                    .type(torch.long)
                    .to(self.device)
                )

                if self.prompt_type == "GPPT":
                    node_embedding = self.gnn(self.data.x, self.data.edge_index)
                    self.prompt.weigth_init(
                        node_embedding, self.data.edge_index, self.data.y, idx_train
                    )

                if self.prompt_type in [
                    "GPF",
                    "GPF-plus",
                    "None",
                ]:
                    train_graphs = []
                    test_graphs = []
                    val_graphs = []
                    print("distinguishing the train dataset and test dataset...")
                    for graph in self.graphs_list:
                        if graph.index in idx_train:
                            train_graphs.append(graph)
                        elif graph.index in idx_test:
                            test_graphs.append(graph)
                        elif graph.index in idx_val:
                            val_graphs.append(graph)
                    print("Done!!!")

                    train_dataset = GraphDataset(train_graphs)
                    test_dataset = GraphDataset(test_graphs)
                    val_dataset = GraphDataset(val_graphs)

                    train_loader = DataLoader(
                        train_dataset, batch_size=self.batch_size, shuffle=True
                    )
                    val_loader = DataLoader(
                        val_dataset, batch_size=self.batch_size, shuffle=False
                    )
                    test_loader = DataLoader(
                        test_dataset, batch_size=self.batch_size, shuffle=False
                    )
                    print("prepare induce graph data is finished!")

                patience = 10
                best_val_roc = 0.0
                cnt_wait = 0
                best_loss = 1e9
                best_model_state = {
                    "gnn": None,
                    "prompt": None,
                    "answering": None,
                }

                for epoch in range(1, self.epochs):
                    t0 = time.time()
                    if self.prompt_type == "None":
                        loss = self.train(
                            train_loader, epoch=epoch, total_epochs=self.epochs
                        )
                    elif self.prompt_type in ["GPF", "GPF-plus"]:
                        loss = self.GPFTrain(
                            train_loader, epoch=epoch, total_epochs=self.epochs
                        )

                    if epoch % 2 == 0:
                        if self.prompt_type == "None":
                            val_acc, _, val_roc, _, _, _, _, _, val_loss, _ = (
                                GNNLinkEva(
                                    val_loader,
                                    self.gnn,
                                    self.answering,
                                    self.device,
                                    epoch=epoch,
                                    total_epochs=self.epochs,
                                )
                            )
                        elif self.prompt_type in ["GPF", "GPF-plus"]:
                            val_acc, _, val_roc, _, _, _, _, _, val_loss, _ = GPFEva(
                                val_loader,
                                self.gnn,
                                self.prompt,
                                self.answering,
                                self.device,
                                epoch=epoch,
                                total_epochs=self.epochs,
                            )

                        print(
                            f"Epoch {epoch}, Validation roc: {val_roc:.4f}, Best so far: {best_val_roc:.4f}"
                        )
                        if val_roc > best_val_roc:
                            best_val_roc = val_roc
                            cnt_wait = 0
                            best_model_state = {
                                "gnn": copy.deepcopy(self.gnn.state_dict()),
                                "prompt": copy.deepcopy(self.prompt.state_dict())
                                if (hasattr(self, "prompt") and self.prompt is not None)
                                else None,
                                "answering": copy.deepcopy(self.answering.state_dict()),
                            }
                            self.save_trained_model(
                                i,
                                best_model_state["gnn"],
                                best_model_state["prompt"],
                                best_model_state["answering"],
                            )
                        else:
                            cnt_wait += 1
                            if cnt_wait >= patience:
                                print("-" * 100)
                                print(
                                    f"Early stopping at epoch {epoch} (val_roc: {val_roc:.4f}, Best: {best_val_roc:.4f})"
                                )
                                break

                    if loss < best_loss:
                        best_loss = loss

                    log_info = f"Epoch {epoch:03d} | Time: {time.time() - t0:.2f}s | Loss: {loss:.4f}"
                    print(log_info)

                import math

                if not math.isnan(loss):
                    batch_best_loss.append(loss)
                    best_val_rocs.append(best_val_roc)
                    print("\nLoading best model for final testing...")
                    best_model_state = self.load_trained_model(i)
                    self.gnn.load_state_dict(best_model_state["gnn"])
                    if best_model_state["prompt"]:
                        self.prompt.load_state_dict(best_model_state["prompt"])
                    self.answering.load_state_dict(best_model_state["answering"])

                    if self.prompt_type == "None":
                        (
                            test_acc,
                            f1,
                            roc,
                            prc,
                            indices,
                            probs,
                            preds,
                            labels,
                            test_loss,
                            test_uncertainty,
                        ) = GNNLinkEva(
                            val_loader,
                            self.gnn,
                            self.answering,
                            self.device,
                            epoch=epoch,
                            total_epochs=self.epochs,
                        )
                    elif self.prompt_type in ["GPF", "GPF-plus"]:
                        (
                            test_acc,
                            f1,
                            roc,
                            prc,
                            indices,
                            probs,
                            preds,
                            labels,
                            test_loss,
                            test_uncertainty,
                        ) = GPFEva(
                            test_loader,
                            self.gnn,
                            self.prompt,
                            self.answering,
                            self.device,
                            epoch=self.epochs,
                            total_epochs=self.epochs,
                        )

                    print(
                        f"Final True Accuracy: {test_acc:.4f} | Macro F1 Score: {f1:.4f} | AUROC: {roc:.4f} | AUPRC: {prc:.4f}"
                    )
                    print("best_loss", batch_best_loss)

                    test_accs.append(test_acc)
                    f1s.append(f1)
                    rocs.append(roc)
                    prcs.append(prc)

        mean_test_acc = np.mean(test_accs)
        std_test_acc = np.std(test_accs)
        mean_f1 = np.mean(f1s)
        std_f1 = np.std(f1s)
        mean_roc = np.mean(rocs)
        std_roc = np.std(rocs)
        mean_prc = np.mean(prcs)
        std_prc = np.std(prcs)
        print("Acc List", test_accs)
        print(f"Final best | test Accuracy {mean_test_acc:.4f}±{std_test_acc:.4f}(std)")
        print(f"Final best | test F1 {mean_f1:.4f}±{std_f1:.4f}(std)")
        print(f"Final best | AUROC {mean_roc:.4f}±{std_roc:.4f}(std)")
        print(f"Final best | AUPRC {mean_prc:.4f}±{std_prc:.4f}(std)")

        print(
            self.pre_train_type, self.gnn_type, self.prompt_type, "Link Task completed"
        )
        mean_best = np.mean(best_val_rocs)

        return (
            mean_best,
            mean_test_acc,
            std_test_acc,
            mean_f1,
            std_f1,
            mean_roc,
            std_roc,
            mean_prc,
            std_prc,
            test_accs,
            f1s,
            rocs,
            prcs,
        )

    def predict(
        self,
        model_path,
        graphs_list_pre,
        batch_size=32,
        use_test_preprocess=True,
        return_embed=False,
    ):
        """
        Predict on induced graphs with a pretrained model and optionally export final fused embeddings.

        Args:
            model_path (str): Path to the pretrained .pt model.
            graphs_list_pre (list): Induced graphs used for testing.
            batch_size (int, optional): DataLoader batch size. Defaults to 32.
            use_test_preprocess (bool, optional):
                True uses preprocess_features_test; False uses preprocess_features. Defaults to True.
            return_embed (bool, optional):
                True exports final fused 5d embeddings with metadata; False returns only evaluation results.

        Returns:
            tuple: Standard metrics. When return_embed=True, the merged embedding result is also saved locally.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"No model found at {model_path}")

        state_dict = torch.load(model_path, map_location=self.device)
        print(f"Model loaded from {model_path}")

        self.initialize_gnn()

        if self.prompt_type in [
            "GPF",
            "GPF-plus",
            "None",
        ]:
            if use_test_preprocess:
                print("Using preprocess_features_test...")
                (
                    graphs_list_pre,
                    self.src_input_dim,
                    self.tar_input_dim,
                    self.src_lm_input_dim,
                    self.tar_lm_input_dim,
                ) = preprocess_features_test(self, graphs_list_pre)
            else:
                print("Using preprocess_features (standard)...")
                (
                    graphs_list_pre,
                    self.src_input_dim,
                    self.tar_input_dim,
                    self.src_lm_input_dim,
                    self.tar_lm_input_dim,
                ) = preprocess_features(self, graphs_list_pre)

            print(
                f"Run: src_lm_input_dim {self.src_lm_input_dim}, tar_lm_input_dim {self.tar_lm_input_dim}"
            )

            self.answering = FeatureFusion(
                hid_dim=self.hid_dim,
                src_lm_input_dim=self.src_lm_input_dim,
                tar_lm_input_dim=self.tar_lm_input_dim,
                output_dim=self.output_dim,
                unify_dim=128,
                num_heads=8,
            ).to(self.device)

        self.initialize_prompt()

        self.gnn.load_state_dict(state_dict["gnn"])
        if "prompt" in state_dict and state_dict["prompt"] is not None:
            self.prompt.load_state_dict(state_dict["prompt"])
        self.answering.load_state_dict(state_dict["answering"])

        if self.prompt_type in [
            "GPF",
            "GPF-plus",
            "None",
        ]:
            test_dataset = GraphDataset(graphs_list_pre)
            test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
            print("Prepare predict data loader finished!")

            if self.prompt_type == "None":
                eva_res = GNNLinkEva(
                    test_loader,
                    self.gnn,
                    self.answering,
                    self.device,
                    epoch=10,
                    total_epochs=self.epochs,
                )
            elif self.prompt_type in ["GPF", "GPF-plus"]:
                eva_res = GPFEva(
                    test_loader,
                    self.gnn,
                    self.prompt,
                    self.answering,
                    self.device,
                    epoch=10,
                    total_epochs=self.epochs,
                    return_embed=return_embed,
                )

            if return_embed:
                *metrics, total_src_ids, total_tar_ids, total_embeddings = eva_res

                (
                    acc,
                    f1,
                    roc,
                    prc,
                    total_indices,
                    total_probs,
                    total_preds,
                    total_labels,
                    avg_loss,
                    total_uncertainties,
                ) = metrics

                print(
                    "🔄 Successfully captured aligned IDs and embeddings from evidential core layer!"
                )

                lengths = [
                    len(total_src_ids),
                    len(total_tar_ids),
                    len(total_probs),
                    len(total_preds),
                    len(total_labels),
                    len(total_uncertainties),
                ]
                if len(set(lengths)) != 1:
                    raise ValueError(
                        f"Matrix lengths are inconsistent: low-level IDs and metrics differ. Check batch concatenation.\n"
                        f"   E (src_ids): {lengths[0]}, P (tar_ids): {lengths[1]}, "
                        f"   probs: {lengths[2]}, preds: {lengths[3]}, "
                        f"   labels: {lengths[4]}"
                    )

                save_folder = (
                    f"./Experiment/features/{self.dataset_name}/predict_features"
                )
                os.makedirs(save_folder, exist_ok=True)

                df_res = pd.DataFrame(
                    {
                        "E": total_src_ids,
                        "P": total_tar_ids,
                        "probs": total_probs,
                        "preds": total_preds,
                        "labels": total_labels,
                        "uncertainty": total_uncertainties,
                    }
                )

                merged_data = {
                    "metadata": df_res,
                    "fusion_embs": torch.tensor(total_embeddings),
                }

                merged_path = os.path.join(
                    save_folder, "predict_merged_results_and_embs.pt"
                )
                torch.save(merged_data, merged_path)

                print(
                    f"🎉 Success: All prediction metadata and embeddings have been saved to: {merged_path}"
                )
                print(
                    f"   (Contains: metadata DataFrame [{len(df_res)} rows] + fusion_embs tensor {torch.tensor(total_embeddings).shape})"
                )

                return tuple(metrics)
            else:
                return eva_res

        raise ValueError(f"Unsupported prompt_type for prediction: {self.prompt_type}")

    def extract_attention_weights(
        self,
        model_path,
        graphs_list_pre,
        target_src_idx,
        target_tar_idx,
        save_dir="./Experiment/attention_weights",
        batch_size=32,
        use_test_preprocess=True,
        overwrite=True,
    ):
        """
        Load the model once, then extract and save attention weights for selected molecule-protein pairs.

        Args:
            target_src_idx (list): Target molecule IDs.
            target_tar_idx (list): Target protein IDs aligned one-to-one with source IDs.
            overwrite (bool): Replace existing weight files when True.
        """

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"No model found at {model_path}")
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        src_list = [
            str(i)
            for i in (
                target_src_idx if isinstance(target_src_idx, list) else [target_src_idx]
            )
        ]
        tar_list = [
            str(j)
            for j in (
                target_tar_idx if isinstance(target_tar_idx, list) else [target_tar_idx]
            )
        ]

        target_pairs = set(zip(src_list, tar_list))
        print(f"🚀 Batch Extraction Started. Target Specific Pairs: {target_pairs}")

        state_dict = torch.load(model_path, map_location=self.device)
        self.initialize_gnn()

        if self.prompt_type in [
            "GPF",
            "GPF-plus",
            "None",
        ]:
            if use_test_preprocess:
                (
                    graphs_list_pre,
                    self.src_input_dim,
                    self.tar_input_dim,
                    self.src_lm_input_dim,
                    self.tar_lm_input_dim,
                ) = preprocess_features_test(self, graphs_list_pre)
            else:
                (
                    graphs_list_pre,
                    self.src_input_dim,
                    self.tar_input_dim,
                    self.src_lm_input_dim,
                    self.tar_lm_input_dim,
                ) = preprocess_features(self, graphs_list_pre)

        self.answering = FeatureFusion(
            hid_dim=self.hid_dim,
            src_lm_input_dim=self.src_lm_input_dim,
            tar_lm_input_dim=self.tar_lm_input_dim,
            output_dim=self.output_dim,
            unify_dim=128,
            num_heads=8,
        ).to(self.device)

        self.initialize_prompt()

        self.gnn.load_state_dict(state_dict["gnn"])
        if "prompt" in state_dict and state_dict["prompt"] is not None:
            self.prompt.load_state_dict(state_dict["prompt"])
        self.answering.load_state_dict(state_dict["answering"])

        test_dataset = GraphDataset(graphs_list_pre)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        self.gnn.eval()
        self.answering.eval()
        if self.prompt is not None:
            self.prompt.eval()

        all_extracted_results = []

        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(self.device)

                batch_idx_gnn = torch.arange(batch.num_graphs, device=self.device)
                src_batch = batch_idx_gnn.repeat_interleave(batch.src_lm_len)
                tar_batch = batch_idx_gnn.repeat_interleave(batch.tar_lm_len)

                graph_x = batch.x
                if self.prompt is not None:
                    if self.prompt_type in ["GPF", "GPF-plus"]:
                        graph_x = self.prompt.add(batch.x)

                graph_emb = self.gnn(graph_x, batch.edge_index, batch.batch)

                answering_out = self.answering(
                    graph_emb,
                    batch.src_lm_feature,
                    batch.src_lm_matrix,
                    batch.tar_lm_feature,
                    batch.tar_lm_matrix,
                    src_batch,
                    tar_batch,
                    need_weights=True,
                    average_attn_weights=False,
                )

                _, c_attn_weights, p_attn_weights = answering_out

                if hasattr(batch, "src_node_idx") and hasattr(
                    batch, "original_indices"
                ):
                    node_offsets = batch.ptr[:-1]
                    src_global_idx = batch.src_node_idx.flatten() + node_offsets
                    tar_global_idx = batch.tar_node_idx.flatten() + node_offsets

                    cur_src_ids = batch.original_indices[src_global_idx].tolist()
                    cur_tar_ids = batch.original_indices[tar_global_idx].tolist()

                    for i in range(batch.num_graphs):
                        current_pair = (str(cur_src_ids[i]), str(cur_tar_ids[i]))

                        if current_pair in target_pairs:
                            src_id, tar_id = current_pair
                            print(f"✅ Match Found: {src_id} <-> {tar_id}")

                            c_attn = c_attn_weights[i].detach().cpu()
                            p_attn = p_attn_weights[i].detach().cpu()

                            file_prefix = f"Attn_Src{src_id}_Tar{tar_id}"
                            save_path_c = os.path.join(
                                save_dir, f"{file_prefix}_C2P.pt"
                            )
                            save_path_p = os.path.join(
                                save_dir, f"{file_prefix}_P2C.pt"
                            )

                            c_exists = os.path.exists(save_path_c)
                            p_exists = os.path.exists(save_path_p)
                            if overwrite or not c_exists:
                                torch.save(c_attn, save_path_c)
                            if overwrite or not p_exists:
                                torch.save(p_attn, save_path_p)
                            if not overwrite and c_exists and p_exists:
                                print(
                                    "Skipping existing attention weights: "
                                    f"{src_id} <-> {tar_id}"
                                )

                            all_extracted_results.append(
                                {
                                    "src_id": src_id,
                                    "tar_id": tar_id,
                                    "c_attn_path": save_path_c,
                                    "p_attn_path": save_path_p,
                                    "c_attn_existing": c_exists,
                                    "p_attn_existing": p_exists,
                                }
                            )

        print(f"🎉 Task Finished. Total extracted: {len(all_extracted_results)}")
        return all_extracted_results

    def curriculum_run(
        self,
        graphs_lists,
        sample_folder_bases,
        num_levels=3,
        epochs_per_level=None,
        total_epochs=1000,
        distill_alpha=0,
        T=4.0,
        replay_ratio=0,
        model_dir=None,
    ):
        """
        Cumulative curriculum learning with an RL teacher and adaptive replay.

        The public signature is intentionally unchanged.  Positive graphs are
        treated as a shared pool (one copy per epoch), while each curriculum
        level contributes only its negative pool.  Later stages train on all
        previously seen negative pools.  A compact Q-learning teacher observes
        validation progress, weakness and forgetting, then selects the next
        negative-sampling recipe.  Checkpoints are selected by both mean and
        worst-level AUROC rather than the current level alone.
        """
        if num_levels <= 0:
            raise ValueError("num_levels must be positive")
        if len(graphs_lists) != num_levels or len(sample_folder_bases) != num_levels:
            raise ValueError(
                "graphs_lists, sample_folder_bases and num_levels must describe "
                "the same number of curriculum levels"
            )
        if epochs_per_level is None:
            epochs_per_level = max(1, total_epochs // num_levels)

        validation_interval = 4
        forgetting_tolerance = 0.02
        probability_floor = min(0.15, 0.9 / num_levels)
        final_test_rocs = []

        def graph_label(graph):
            return int(graph.y.view(-1)[0].item())

        def graph_key(graph):
            """Stable target-edge key used to remove repeated positives."""
            try:
                loop_mask = graph.edge_index[0] == graph.edge_index[1]
                local_nodes = graph.edge_index[0][loop_mask].unique()
                if len(local_nodes) >= 2 and hasattr(graph, "original_indices"):
                    endpoints = [
                        int(graph.original_indices[local_nodes[0]].item()),
                        int(graph.original_indices[local_nodes[1]].item()),
                    ]
                    return tuple(sorted(endpoints))
            except (AttributeError, IndexError, TypeError, RuntimeError):
                pass
            index = graph.index
            if torch.is_tensor(index):
                index = index.view(-1)[0].item()
            return ("index", int(index))

        def copy_state():
            return {
                "gnn": copy.deepcopy(self.gnn.state_dict()),
                "prompt": copy.deepcopy(self.prompt.state_dict())
                if getattr(self, "prompt", None) is not None
                else None,
                "answering": copy.deepcopy(self.answering.state_dict()),
            }

        def restore_state(state):
            self.gnn.load_state_dict(state["gnn"])
            self.answering.load_state_dict(state["answering"])
            if (
                state.get("prompt") is not None
                and getattr(self, "prompt", None) is not None
            ):
                self.prompt.load_state_dict(state["prompt"])

        def base_negative_probabilities(level):
            seen = level + 1
            if seen == 1:
                probs = np.array([1.0], dtype=float)
            elif replay_ratio and replay_ratio > 0:
                old_mass = float(np.clip(replay_ratio, 0.15, 0.75))
                probs = np.full(seen, old_mass / (seen - 1), dtype=float)
                probs[-1] = 1.0 - old_mass
            elif seen == 2:
                probs = np.array([0.40, 0.60], dtype=float)
            elif seen == 3:
                probs = np.array([0.25, 0.30, 0.45], dtype=float)
            else:
                probs = np.arange(1, seen + 1, dtype=float)
                probs /= probs.sum()
            return probs / probs.sum()

        def add_probability_floor(probs):
            probs = np.asarray(probs, dtype=float)
            probs = np.maximum(probs, 0.0)
            if probs.sum() == 0:
                probs = np.ones_like(probs)
            probs /= probs.sum()
            floor = min(probability_floor, 0.9 / len(probs))
            fixed = np.zeros(len(probs), dtype=bool)
            result = probs.copy()

            for _ in range(len(probs)):
                newly_fixed = (~fixed) & (result < floor)
                if not newly_fixed.any():
                    break
                fixed |= newly_fixed
                result[fixed] = floor
                free = ~fixed
                if not free.any():
                    break
                remaining = 1.0 - floor * int(fixed.sum())
                free_mass = probs[free].sum()
                result[free] = (
                    remaining / int(free.sum())
                    if free_mass == 0
                    else probs[free] / free_mass * remaining
                )
            return result / result.sum()

        def scheduled_negative_probabilities(level, epoch, phase_epochs):
            """Smoothly introduce a new level instead of an abrupt stage jump."""
            target = base_negative_probabilities(level)
            if level == 0:
                return target
            previous = np.pad(
                base_negative_probabilities(level - 1), (0, 1), constant_values=0.0
            )
            transition_epochs = min(20, max(5, phase_epochs // 10))
            progress = min(1.0, epoch / transition_epochs)
            return (1.0 - progress) * previous + progress * target

        def sample_without_positive_replacement(pool, count, rng):
            if not pool or count <= 0:
                return []
            if count <= len(pool):
                return rng.sample(pool, count)

            sampled = list(pool)
            sampled.extend(rng.choice(pool) for _ in range(count - len(pool)))
            rng.shuffle(sampled)
            return sampled

        def make_epoch_loader(positive_pools, negative_pools, seen, probs, seed):
            positive_by_key = {}
            for level_positive_pool in positive_pools[:seen]:
                for graph in level_positive_pool:
                    positive_by_key.setdefault(graph_key(graph), graph)
            shared_positives = list(positive_by_key.values())
            if not shared_positives:
                raise ValueError(
                    "No positive training graphs found in the seen curriculum levels"
                )

            probs = np.asarray(probs[:seen], dtype=float)
            probs /= probs.sum()
            negative_total = len(shared_positives)
            raw_counts = probs * negative_total
            counts = np.floor(raw_counts).astype(int)
            remainder = negative_total - int(counts.sum())
            if remainder > 0:
                order = np.argsort(-(raw_counts - counts))
                for idx in order[:remainder]:
                    counts[idx] += 1

            rng = random.Random(seed)
            selected_negatives = []
            for level_idx in range(seen):
                selected_negatives.extend(
                    sample_without_positive_replacement(
                        negative_pools[level_idx], int(counts[level_idx]), rng
                    )
                )
            epoch_graphs = shared_positives + selected_negatives
            rng.shuffle(epoch_graphs)
            return DataLoader(
                GraphDataset(epoch_graphs),
                batch_size=self.batch_size,
                shuffle=True,
            )

        def evaluate_loader(loader):
            if self.prompt_type == "None":
                result = GNNLinkEva(loader, self.gnn, self.answering, self.device)
            elif self.prompt_type in ["GPF", "GPF-plus"]:
                result = GPFEva(
                    loader, self.gnn, self.prompt, self.answering, self.device
                )
            else:
                raise ValueError(
                    f"Unsupported curriculum prompt type: {self.prompt_type}"
                )
            if len(result) < 9:
                raise ValueError(
                    "Evaluation function must return metrics, predictions and labels"
                )
            return {
                "acc": float(result[0]),
                "f1": float(result[1]),
                "roc": float(result[2]),
                "prc": float(result[3]),
                "preds": result[6],
                "labels": result[7],
                "loss": float(result[8]),
            }

        def evaluate_levels(loaders, seen, prefix="Validation"):
            metrics = []
            for level_idx in range(seen):
                result = evaluate_loader(loaders[level_idx])
                preds = result["preds"]
                labels = result["labels"]
                fn = int(((preds == 0) & (labels == 1)).sum().item())
                fp = int(((preds == 1) & (labels == 0)).sum().item())
                print(
                    f"  > Level {level_idx + 1} {prefix} | "
                    f"ROC: {result['roc']:.4f} | PRC: {result['prc']:.4f} | "
                    f"FN: {fn:4d} | FP: {fp:4d}"
                )
                metrics.append(result)
            return metrics

        def comprehensive_score(metrics):
            rocs = np.array([item["roc"] for item in metrics], dtype=float)

            return float(0.70 * rocs.mean() + 0.30 * rocs.min())

        def competence_values(metrics):
            """Combine AUROC and AUPRC into the feedback observed by the teacher."""
            return np.array(
                [0.70 * item["roc"] + 0.30 * item["prc"] for item in metrics],
                dtype=float,
            )

        def teacher_objective(metrics):
            """Reward balanced performance while retaining a target-task emphasis."""
            competences = competence_values(metrics)
            return float(
                0.55 * competences.mean()
                + 0.30 * competences.min()
                + 0.15 * competences[-1]
            )

        def teacher_reward(previous_score, current_score, forgetting, retention_ok):
            """Return delayed validation reward for one curriculum decision."""
            forgetting = np.asarray(forgetting, dtype=float)
            reward = 5.0 * (current_score - previous_score)
            if len(forgetting):
                reward -= 2.0 * float(forgetting.mean())
                reward -= 3.0 * float(forgetting.max())
            if not retention_ok:
                reward -= 0.10
            return float(reward)

        def mix_teacher_with_schedule(scheduled, teacher_probs, training_progress):
            """Keep the human difficulty prior early and trust RL more over time."""
            teacher_influence = 0.20 + 0.50 * float(
                np.clip(training_progress, 0.0, 1.0)
            )
            mixed = (
                (1.0 - teacher_influence) * np.asarray(scheduled, dtype=float)
                + teacher_influence * np.asarray(teacher_probs, dtype=float)
            )
            return add_probability_floor(mixed), teacher_influence

        def train_one_epoch(train_loader, epoch, phase_epochs):
            if self.prompt_type == "None":
                return self.train(
                    train_loader,
                    previous_teachers=None,
                    distill_alpha=distill_alpha,
                    T=T,
                    epoch=epoch,
                    total_epochs=phase_epochs,
                )
            if self.prompt_type in ["GPF", "GPF-plus"]:
                return self.GPFTrain(
                    train_loader,
                    previous_teachers=None,
                    distill_alpha=distill_alpha,
                    T=T,
                    epoch=epoch,
                    total_epochs=phase_epochs,
                )
            raise ValueError(f"Unsupported curriculum prompt type: {self.prompt_type}")

        for task_id in range(1, self.task_num + 1):
            print(
                f"\n{'=' * 120}\nCURRICULUM TASK {task_id}/{self.task_num}\n{'=' * 120}"
            )

            self.initialize_gnn()
            self.initialize_prompt()

            processed_lists = [None] * num_levels
            lm_dims = None
            for level_idx, current_g_list in enumerate(graphs_lists):
                if current_g_list is None:
                    raise ValueError(f"graphs_lists[{level_idx}] is None")
                processed, _, _, src_dim, tar_dim = preprocess_features(
                    self, current_g_list
                )
                processed_lists[level_idx] = processed
                current_dims = (src_dim, tar_dim)
                if lm_dims is None:
                    lm_dims = current_dims
                elif current_dims != lm_dims:
                    raise ValueError(
                        f"LM feature dimensions differ across levels: {lm_dims} vs {current_dims}"
                    )

            self.answering = FeatureFusion(
                hid_dim=self.hid_dim,
                src_lm_input_dim=lm_dims[0],
                tar_lm_input_dim=lm_dims[1],
                output_dim=self.output_dim,
                unify_dim=128,
                num_heads=8,
            ).to(self.device)
            self.initialize_optimizer()

            folders = [os.path.join(base, str(task_id)) for base in sample_folder_bases]

            def filter_graphs(graphs_list, idx_tensor):
                valid_indices = set(
                    int(value) for value in idx_tensor.cpu().view(-1).tolist()
                )
                selected = []
                for graph in graphs_list:
                    graph_index = graph.index
                    if torch.is_tensor(graph_index):
                        graph_index = graph_index.view(-1)[0].item()
                    if int(graph_index) in valid_indices:
                        selected.append(graph)
                return selected

            positive_pools = []
            negative_pools = []
            level_val_loaders = []
            level_test_loaders = []
            train_positive_keys = []
            val_positive_keys = []
            test_positive_keys = []

            for level in range(num_levels):
                folder = folders[level]
                required = [
                    os.path.join(folder, "train_idx.pt"),
                    os.path.join(folder, "val_idx.pt"),
                    os.path.join(folder, "test_idx.pt"),
                ]
                missing = [path for path in required if not os.path.exists(path)]
                if missing:
                    raise FileNotFoundError(
                        f"Missing curriculum split files: {missing}"
                    )

                train_graphs = filter_graphs(
                    processed_lists[level], torch.load(required[0], map_location="cpu")
                )
                val_graphs = filter_graphs(
                    processed_lists[level], torch.load(required[1], map_location="cpu")
                )
                test_graphs = filter_graphs(
                    processed_lists[level], torch.load(required[2], map_location="cpu")
                )
                if not train_graphs or not val_graphs or not test_graphs:
                    raise ValueError(
                        f"Level {level + 1} contains an empty train/val/test split"
                    )

                positives = [graph for graph in train_graphs if graph_label(graph) == 1]
                negatives = [graph for graph in train_graphs if graph_label(graph) == 0]
                if not positives or not negatives:
                    raise ValueError(
                        f"Level {level + 1} training split must contain both positive and negative graphs"
                    )
                positive_pools.append(positives)
                negative_pools.append(negatives)
                level_val_loaders.append(
                    DataLoader(
                        GraphDataset(val_graphs),
                        batch_size=self.batch_size,
                        shuffle=False,
                    )
                )
                level_test_loaders.append(
                    DataLoader(
                        GraphDataset(test_graphs),
                        batch_size=self.batch_size,
                        shuffle=False,
                    )
                )
                train_positive_keys.append({graph_key(g) for g in positives})
                val_positive_keys.append(
                    {graph_key(g) for g in val_graphs if graph_label(g) == 1}
                )
                test_positive_keys.append(
                    {graph_key(g) for g in test_graphs if graph_label(g) == 1}
                )

            all_train_positive = set().union(*train_positive_keys)
            all_eval_positive = set().union(*val_positive_keys, *test_positive_keys)
            overlap = all_train_positive & all_eval_positive
            if overlap:
                print(
                    f"WARNING: {len(overlap)} positive target edges appear in training in one level "
                    "and validation/test in another level. Use a shared pair-level split."
                )

            task_start_idx = 0
            if model_dir is not None:
                model_path = os.path.join(model_dir, f"task_{task_id}_model.pt")
                if os.path.exists(model_path):
                    state = torch.load(model_path, map_location=self.device)
                    restore_state(state)
                    task_start_idx = 1
                    print(f"Loaded Level 1 checkpoint: {model_path}")
                else:
                    print(
                        f"Level 1 checkpoint not found for task {task_id}; training from Level 1"
                    )

            historical_best_rocs = np.full(num_levels, -np.inf, dtype=float)
            historical_best_competences = np.full(
                num_levels, -np.inf, dtype=float
            )
            competence_history = [[] for _ in range(num_levels)]
            retention_reference_rocs = np.full(num_levels, np.nan, dtype=float)
            final_comprehensive_state = None
            final_comprehensive_score = -np.inf
            rl_teacher = _RLTeacher(
                num_levels=num_levels,
                seed=task_id * 1009 + 17,
                probability_floor=probability_floor,
            )

            for level in range(task_start_idx, num_levels):
                seen = level + 1
                level_name = (
                    ["Easy", "Medium", "Hard"][level] if level < 3 else f"Level-{seen}"
                )
                print(f"\nSTAGE {seen}/{num_levels} ({level_name})")

                entry_metrics = evaluate_levels(
                    level_val_loaders, seen, prefix="Entry-Val"
                )
                entry_rocs = np.array(
                    [item["roc"] for item in entry_metrics], dtype=float
                )
                historical_best_rocs[:seen] = np.maximum(
                    historical_best_rocs[:seen], entry_rocs
                )

                for old_level in range(level):
                    if np.isnan(retention_reference_rocs[old_level]):
                        retention_reference_rocs[old_level] = entry_rocs[old_level]

                stage_best_state = copy_state()
                stage_best_metrics = entry_metrics
                stage_best_score = comprehensive_score(entry_metrics)
                stage_wait = 0
                stage_patience = max(5, min(10, epochs_per_level // 20))
                entry_competences = competence_values(entry_metrics)
                for level_idx, competence in enumerate(entry_competences):
                    competence_history[level_idx].append(float(competence))
                historical_best_competences[:seen] = np.maximum(
                    historical_best_competences[:seen], entry_competences
                )

                global_progress = (
                    level * epochs_per_level + 1
                ) / max(1, num_levels * epochs_per_level)
                teacher_state, teacher_signals = rl_teacher.observe_state(
                    entry_competences,
                    competence_history,
                    historical_best_competences,
                    global_progress,
                )
                teacher_action, teacher_epsilon = rl_teacher.select_action(
                    teacher_state,
                    teacher_signals["priority"],
                    global_progress,
                )
                teacher_probs = rl_teacher.action_probabilities(
                    seen, teacher_action
                )
                initial_schedule = scheduled_negative_probabilities(
                    level, 1, epochs_per_level
                )
                adaptive_probs, teacher_influence = mix_teacher_with_schedule(
                    initial_schedule,
                    teacher_probs,
                    global_progress,
                )
                previous_teacher_score = teacher_objective(entry_metrics)
                print(
                    f"  RL Teacher | action={rl_teacher.action_name(teacher_action)} | "
                    f"epsilon={teacher_epsilon:.3f} | "
                    f"influence={teacher_influence:.3f} | "
                    f"negative sampling={np.round(adaptive_probs, 3).tolist()}"
                )

                for level_epoch in range(1, epochs_per_level + 1):
                    train_loader = make_epoch_loader(
                        positive_pools,
                        negative_pools,
                        seen,
                        adaptive_probs,
                        seed=task_id * 100000 + level * 10000 + level_epoch,
                    )
                    train_loss = train_one_epoch(
                        train_loader, level_epoch, epochs_per_level
                    )

                    if level_epoch % validation_interval != 0:
                        continue

                    print(
                        f"Epoch {level_epoch:03d} | loss={train_loss:.5f} | "
                        f"negative sampling={np.round(adaptive_probs, 3).tolist()}"
                    )
                    current_metrics = evaluate_levels(level_val_loaders, seen)
                    current_rocs = np.array(
                        [item["roc"] for item in current_metrics], dtype=float
                    )
                    score = comprehensive_score(current_metrics)

                    retention_ok = True
                    if level > 0:
                        retention_ok = bool(
                            np.all(
                                current_rocs[:level]
                                >= retention_reference_rocs[:level]
                                - forgetting_tolerance
                            )
                        )

                    current_competences = competence_values(current_metrics)
                    for level_idx, competence in enumerate(current_competences):
                        competence_history[level_idx].append(float(competence))
                    global_progress = (
                        level * epochs_per_level + level_epoch
                    ) / max(1, num_levels * epochs_per_level)
                    next_teacher_state, next_teacher_signals = (
                        rl_teacher.observe_state(
                            current_competences,
                            competence_history,
                            historical_best_competences,
                            global_progress,
                        )
                    )
                    current_teacher_score = teacher_objective(current_metrics)
                    reward = teacher_reward(
                        previous_teacher_score,
                        current_teacher_score,
                        next_teacher_signals["forgetting"],
                        retention_ok,
                    )
                    rl_teacher.update(
                        teacher_state,
                        teacher_action,
                        reward,
                        next_teacher_state,
                    )

                    historical_best_rocs[:seen] = np.maximum(
                        historical_best_rocs[:seen], current_rocs
                    )
                    historical_best_competences[:seen] = np.maximum(
                        historical_best_competences[:seen], current_competences
                    )

                    next_action, teacher_epsilon = rl_teacher.select_action(
                        next_teacher_state,
                        next_teacher_signals["priority"],
                        global_progress,
                    )
                    teacher_probs = rl_teacher.action_probabilities(
                        seen, next_action
                    )
                    next_schedule = scheduled_negative_probabilities(
                        level,
                        min(level_epoch + 1, epochs_per_level),
                        epochs_per_level,
                    )
                    target_probs, teacher_influence = mix_teacher_with_schedule(
                        next_schedule,
                        teacher_probs,
                        global_progress,
                    )
                    adaptive_probs = add_probability_floor(
                        0.60 * adaptive_probs + 0.40 * target_probs
                    )
                    print(
                        f"  RL Teacher | reward={reward:+.5f} | "
                        f"next={rl_teacher.action_name(next_action)} | "
                        f"epsilon={teacher_epsilon:.3f} | "
                        f"influence={teacher_influence:.3f} | "
                        f"progress={np.round(next_teacher_signals['slopes'], 4).tolist()} | "
                        f"forgetting={np.round(next_teacher_signals['forgetting'], 4).tolist()}"
                    )
                    teacher_state = next_teacher_state
                    teacher_action = next_action
                    previous_teacher_score = current_teacher_score

                    if retention_ok and score > stage_best_score + 1e-4:
                        stage_best_score = score
                        stage_best_state = copy_state()
                        stage_best_metrics = current_metrics
                        stage_wait = 0
                    else:
                        stage_wait += 1
                        if not retention_ok:
                            print(
                                "  Checkpoint rejected: an earlier level dropped more than "
                                f"{forgetting_tolerance:.2%} from the stage-entry model."
                            )
                        if stage_wait >= stage_patience:
                            print("  Adaptive curriculum early stopping triggered.")
                            break

                restore_state(stage_best_state)

                self.initialize_optimizer()
                stage_best_rocs = np.array(
                    [item["roc"] for item in stage_best_metrics], dtype=float
                )
                historical_best_rocs[:seen] = np.maximum(
                    historical_best_rocs[:seen], stage_best_rocs
                )
                print(
                    f"Stage {seen} best comprehensive score: {stage_best_score:.4f}; "
                    f"ROCs={np.round(stage_best_rocs, 4).tolist()}"
                )
                if np.isnan(retention_reference_rocs[level]):
                    retention_reference_rocs[level] = stage_best_rocs[level]

                if level == num_levels - 1:
                    final_comprehensive_state = copy.deepcopy(stage_best_state)
                    final_comprehensive_score = stage_best_score

            consolidation_epochs = min(20, max(5, epochs_per_level // 10))
            print(
                f"\nBALANCED CONSOLIDATION ({consolidation_epochs} epochs, "
                "equal negative-level sampling)"
            )
            consolidation_entry = evaluate_levels(
                level_val_loaders, num_levels, prefix="Consolidation-Entry"
            )
            consolidation_entry_rocs = np.array(
                [item["roc"] for item in consolidation_entry], dtype=float
            )
            consolidation_best_state = copy_state()
            consolidation_best_score = comprehensive_score(consolidation_entry)
            uniform_probs = np.full(num_levels, 1.0 / num_levels, dtype=float)
            consolidation_wait = 0

            for epoch in range(1, consolidation_epochs + 1):
                train_loader = make_epoch_loader(
                    positive_pools,
                    negative_pools,
                    num_levels,
                    uniform_probs,
                    seed=task_id * 1000000 + epoch,
                )
                train_loss = train_one_epoch(train_loader, epoch, consolidation_epochs)
                if epoch % validation_interval != 0:
                    continue
                print(f"Consolidation epoch {epoch:03d} | loss={train_loss:.5f}")
                metrics = evaluate_levels(level_val_loaders, num_levels)
                rocs = np.array([item["roc"] for item in metrics], dtype=float)
                score = comprehensive_score(metrics)
                retention_floor = np.maximum(
                    retention_reference_rocs - forgetting_tolerance,
                    consolidation_entry_rocs - 0.015,
                )
                retention_ok = bool(np.all(rocs >= retention_floor))
                if retention_ok and score > consolidation_best_score + 1e-4:
                    consolidation_best_score = score
                    consolidation_best_state = copy_state()
                    consolidation_wait = 0
                else:
                    consolidation_wait += 1
                    if consolidation_wait >= 5:
                        break

            restore_state(consolidation_best_state)
            if consolidation_best_score >= final_comprehensive_score:
                final_comprehensive_state = copy.deepcopy(consolidation_best_state)
                final_comprehensive_score = consolidation_best_score
            elif final_comprehensive_state is not None:
                restore_state(final_comprehensive_state)
            else:
                final_comprehensive_state = copy_state()

            self.save_trained_model(
                task_id,
                final_comprehensive_state["gnn"],
                final_comprehensive_state["prompt"],
                final_comprehensive_state["answering"],
            )

            print(
                f"\nTASK {task_id} FINAL TEST | validation selection score="
                f"{final_comprehensive_score:.4f}"
            )
            level_test_rocs = []
            for level in range(num_levels):
                result = evaluate_loader(level_test_loaders[level])
                preds = result["preds"]
                labels = result["labels"]
                tn = int(((preds == 0) & (labels == 0)).sum().item())
                fp = int(((preds == 1) & (labels == 0)).sum().item())
                fn = int(((preds == 0) & (labels == 1)).sum().item())
                tp = int(((preds == 1) & (labels == 1)).sum().item())
                print(
                    f"Level {level + 1} Test -> AUROC: {result['roc']:.4f} | "
                    f"AUPRC: {result['prc']:.4f} | TN:{tn:4d} FP:{fp:4d} "
                    f"FN:{fn:4d} TP:{tp:4d}"
                )
                level_test_rocs.append(result["roc"])
            final_test_rocs.append(float(np.mean(level_test_rocs)))

        return (
            float(np.mean(final_test_rocs)),
            float(np.std(final_test_rocs)),
            final_test_rocs,
        )
