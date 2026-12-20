import torch
import torch_geometric
from torch_geometric.data import Data,Dataset
from torch_geometric.utils import from_networkx, to_networkx

from torch_geometric.nn import Node2Vec
from torch_geometric.datasets import Planetoid

import networkx as nx

from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from datetime import datetime

from thesis_embeddings.utils import file_name_generator
from thesis_embeddings.utils import set_seeds_and_device

from thesis_embeddings.training import set_loader_and_optimizer
from thesis_embeddings.training import model_init
from thesis_embeddings.training import model_training_n2v
from thesis_embeddings.training import create_parameters_dict

import os
import time
import random
import json
import pickle
import copy
import os.path as osp
from pprint import pprint


def _train_node2vec_grid(data_list, num_training_epochs, parameter_dicts, device, model_save_path):
    # Seeds/device and the p/q grid used to be set up at import time (as module globals used as default
    # arguments); they are now created on first call, so importing this module has no side effects.
    if device is None:
        device = set_seeds_and_device()
    if parameter_dicts is None:
        parameter_dicts = create_parameters_dict()

    # TODO: for loop for parameter_dicts - prep for hyperparameter tuning - how to score?

    for data in data_list:
        for key, value in parameter_dicts.items():
            print(f"Running with {key} = {value}")
            # data = graph_lib.create_masks(data)
            model = model_init(value,data)

            loader, optimizer = set_loader_and_optimizer(model)

            best_state, training_history = model_training_n2v(
                model,
                value,
                data,
                loader,
                optimizer,
                num_training_epochs,
                device,
                model_save_path=model_save_path
            )
    # TODO: return results? what is the right format? pictures for sure


def train_node2vecs(data_list:list, num_training_epochs:int = 6, parameter_dicts = None, device = None):
    """Train node2vec over the p/q grid for each graph; saves models under ../training_data/models/."""
    _train_node2vec_grid(data_list, num_training_epochs, parameter_dicts, device, '../training_data/models/')


def train_node2vec(data_list:list, num_training_epochs:int = 6, parameter_dicts = None, device = None):
    """Same as train_node2vecs, but saves models under ./training_data/models/."""
    _train_node2vec_grid(data_list, num_training_epochs, parameter_dicts, device, './training_data/models/')
