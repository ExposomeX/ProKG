from torch_geometric.data import Dataset


class GraphDataset(Dataset):
    def __init__(self, graphs):
        """
        Initialize a graph dataset.
        :param graphs: List of graph objects.
        """
        super(GraphDataset, self).__init__()
        self.graphs = graphs

    def len(self):
        """
        Return the number of graphs in the dataset.
        :return: Dataset size.
        """
        return len(self.graphs)

    def get(self, idx):
        """
        Return the graph at the given index.
        :param idx: Graph index.
        :return: Graph object.
        """
        graph = self.graphs[idx]

        return graph
