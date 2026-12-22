import torch
import torch_geometric
from torch_geometric.data import Data,Dataset
from torch_geometric.utils import from_networkx, to_networkx

from networkx.algorithms.community.modularity_max import greedy_modularity_communities

from torch_geometric.nn import Node2Vec
from torch_geometric.datasets import Planetoid

import networkx as nx

from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from datetime import datetime

import os
import time
import random
import json
import pickle
import copy
import os.path as osp
from pprint import pprint

def set_seed(seed: int) -> None:
    """Seed every random number generator the experiments use: Python, NumPy, PyTorch (CPU and CUDA) and PyG.

    The one place seeds are set (CLAUDE.md: "seed everything through one helper").
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # no-op without CUDA
    torch_geometric.seed_everything(seed)


def set_seeds_and_device():
    """Thesis-era helper: seed everything with 42 and return 'cuda' or 'cpu'. Kept for the legacy notebooks."""
    SEED = 42
    set_seed(SEED)

    if torch.cuda.is_available():
        device = 'cuda'
    else:
        device = 'cpu'
    print(f"Using device: {device}")
    print(f"Random seed set to: {SEED}")

    return device

def y_attribute_checker(graph:nx.Graph) -> bool:
    '''
    This function checks if the y attribute is present in the graph.
    '''
    if not isinstance(graph, nx.Graph):
        raise TypeError("Input must be a networkx graph object")
    
    # Check if 'y' attribute exists for all nodes
    for node in graph.nodes():
        if 'y' not in graph.nodes[node]:
            print(f"Node {node} does not have 'y' attribute.")
            return False
    return True

def nx_to_pytorch_data_converter(g:nx.Graph) -> Data:
    '''
    This function converts a networkx graph to a pytorch geometric graph.
    TODO: vice versa?
    '''
    assert isinstance(g, nx.Graph), "Graph must be a networkx graph object"
    # y should be the transferred node labels, if they exist

    # y = torch.tensor([g.nodes[node]['y'] for node in g.nodes], dtype=torch.long)
    # g.graph["num_classes"] = len(set(y.numpy()))
    
    # TODO: collect all node attributes and add them to the data object
    data = from_networkx(g, group_node_attrs = ['y']) 

    if y_attribute_checker(g) == True:
        # Check if 'y' attribute exists in the graph
        y = torch.tensor([g.nodes[node]['y'] for node in g.nodes], dtype=torch.long)
        data.y = y
    else:
        # If 'y' attribute is not found, raise an error or handle it accordingly
        raise AttributeError("The 'y' attribute is missing for some nodes in the graph.")
    creation_func = g.graph.get("creation_function", None)
    if creation_func is not None:
        data.creation_function = g.graph["creation_function"]

    return data

def create_masks(data, train_ratio=0.7):
    num_nodes = data.num_nodes
    indices = torch.randperm(num_nodes)
    train_size = int(train_ratio * num_nodes)
    
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    
    train_mask[indices[:train_size]] = True
    test_mask[indices[train_size:]] = True
    
    data.train_mask = train_mask
    data.test_mask = test_mask
    return data

def file_name_generator(params: dict, model_name:str = None, dataset:str = None, acc = None) -> str:
    """
    Converts a dictionary of parameters to a string in the format:
    "param1name_param1value_param2name_param2value..."
    """
    string_to_return = ""

    if model_name is not None:
        string_to_return += model_name

    if dataset is not None:
        string_to_return += "_" + str(dataset) + "_"
    
    string_to_return += "_".join(f"{k}_{v}" for k, v in params.items())
    
    if acc is not None:
        string_to_return += "_acc" + "_"+str(acc)
        # add acc to string
        # add dataset to string
    
    return string_to_return

def get_best_acc_from_models(params: dict):
    
    pass

def add_greedy_modularity_labels(G: nx.Graph) -> nx.Graph:
    """
    Adds node labels ('y' attribute) to a NetworkX graph based on
    communities found using the greedy modularity maximization algorithm.

    Args:
        G (nx.Graph): The input NetworkX graph.

    Returns:
        nx.Graph: The input graph with the 'y' node attribute added,
                  containing community labels for each node.
                  Returns the original graph if community detection fails.
    """
    if not isinstance(G, nx.Graph):
        print("Error: Input must be a NetworkX Graph object.")
        return G

    try:
        # Find communities using greedy modularity maximization
        # Ensure the graph is undirected for the algorithm if necessary
        # If your graph might be directed, consider converting: G_undirected = G.to_undirected()
        communities = greedy_modularity_communities(G) # Use G or G_undirected

        # Create a partition dictionary mapping node to community ID
        partition = {}
        for i, community_nodes in enumerate(communities):
            for node in community_nodes:
                partition[node] = i # Assign community index as label

        # Set the 'y' attribute on the NetworkX graph nodes
        nx.set_node_attributes(G, partition, 'y')
        print(f"Successfully added 'y' attribute to NetworkX graph with {len(communities)} communities found.")

    except Exception as e:
        print(f"An error occurred during label creation: {e}")
        # Optionally return original graph or raise error

    return G

def add_louvain_community_labels(graph: nx.Graph) -> nx.Graph:
    """
    Detects communities using the Louvain method and sets the 'y' node attribute
    to the community number for each node.
    Returns the modified graph.
    """
    try:
        from networkx.algorithms.community import louvain_partitions
    except ImportError:
        raise ImportError("You need networkx >= 3.2 for louvain_partitions.")

    # Get the finest partition (last in the generator)
    partitions = list(louvain_partitions(graph))
    if not partitions:
        raise ValueError("No partitions found by Louvain algorithm.")
    finest_partition = partitions[-1]

    # Assign community numbers
    node_to_comm = {}
    for comm_num, community in enumerate(finest_partition):
        for node in community:
            node_to_comm[node] = comm_num

    nx.set_node_attributes(graph, node_to_comm, 'y')
    return graph


def power_state() -> str:
    """macOS power source and Low Power Mode, e.g. "battery, low power mode on" (timing depends on it: Low Power
    Mode roughly halves single-thread speed on this MacBook: a node2vec epoch at n = 10^4 took ~38 s in development
    and ~80 s in the 3.4 run, which was most likely on battery). "unknown" elsewhere."""
    import subprocess
    try:
        batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout
        conf = subprocess.run(["pmset", "-g"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    source = "battery" if "Battery Power" in batt else ("AC" if "AC Power" in batt else "unknown source")
    low = next((line.split()[-1] for line in conf.splitlines() if "lowpowermode" in line), None)
    return f"{source}, low power mode {'on' if low == '1' else 'off' if low == '0' else 'unknown'}"

