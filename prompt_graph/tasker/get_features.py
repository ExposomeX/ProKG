import os
import warnings

import torch

from prompt_graph.data import NodePretrain, load4node

from .task import BaseTask

warnings.filterwarnings("ignore")


class get_features(BaseTask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        data, self.input_dim, _ = load4node(self.dataset_name)
        self.initialize_gnn()

        self.gnn.eval()

        data = data.to(self.device)
        self.gnn.to(self.device)

        self.graph_list = NodePretrain(data=data, num_parts=200, split_method="Cluster")

        folder_path = f"./Experiment/features/{self.dataset_name}"
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        file_name = os.path.basename(self.pre_train_model_path)
        model_name = "features_" + os.path.splitext(file_name)[0]

        all_embeddings = []
        all_indices = []

        original_node_indices = []

        for i, subgraph in enumerate(self.graph_list):
            with torch.no_grad():
                embeddings = self.gnn(subgraph.x, subgraph.edge_index)

            subgraph_node_indices = subgraph.x.new_tensor(
                torch.arange(subgraph.x.size(0), device=subgraph.x.device)
            )

            original_node_indices.append(subgraph_node_indices.cpu().numpy())

            embeddings = embeddings.cpu()

            all_embeddings.append(embeddings)
            all_indices.append(subgraph_node_indices)

            del subgraph.x
            del subgraph.edge_index
            del subgraph.batch

            torch.cuda.empty_cache()

        print(f"Computed node embeddings for subgraph {i} and released memory")

        all_embeddings = torch.cat(all_embeddings, dim=0)
        all_indices = torch.cat(all_indices, dim=0)

        original_node_indices = torch.tensor(
            [idx for sublist in original_node_indices for idx in sublist]
        )

        _, sorted_indices = torch.sort(original_node_indices)
        final_embeddings = all_embeddings[sorted_indices]

        embedding_path = os.path.join(folder_path, f"{model_name}.pt")
        torch.save(final_embeddings, embedding_path)
        print(f"All node embeddings saved to {embedding_path}")
