"""Tests for the multi-label SE head and the frozen-encoder TwoSidesModel."""

import torch
from torch_geometric.data import Batch

from src.ddi_risk_explorer.features.graphs import EDGE_FEATURE_DIM, NODE_FEATURE_DIM
from src.ddi_risk_explorer.models.gnn_encoder import GNNEncoder
from src.ddi_risk_explorer.models.se_head import SideEffectHead, TwoSidesModel


def test_se_head_output_shape():
    head = SideEffectHead(embedding_dim=128, num_labels=200)
    emb_a = torch.randn(4, 128)
    emb_b = torch.randn(4, 128)
    logits = head(emb_a, emb_b)
    assert logits.shape == (4, 200)


def test_twosides_model_frozen_encoder_no_grad(aspirin_graph, ibuprofen_graph):
    encoder = GNNEncoder(
        node_features=NODE_FEATURE_DIM,
        edge_features=EDGE_FEATURE_DIM,
        hidden_dim=256,
        embedding_dim=128,
        num_layers=4,
    )
    model = TwoSidesModel(encoder=encoder, num_labels=50, freeze_encoder=True)
    # encoder params should not require grad
    enc_grads = {p.requires_grad for p in model.encoder.parameters()}
    head_grads = {p.requires_grad for p in model.head.parameters()}
    assert enc_grads == {False}
    assert head_grads == {True}

    batch_a = Batch.from_data_list([aspirin_graph])
    batch_b = Batch.from_data_list([ibuprofen_graph])
    logits = model(batch_a, batch_b)
    assert logits.shape == (1, 50)


def test_twosides_model_train_keeps_encoder_in_eval():
    encoder = GNNEncoder(
        node_features=NODE_FEATURE_DIM,
        edge_features=EDGE_FEATURE_DIM,
        hidden_dim=256,
        embedding_dim=128,
        num_layers=4,
    )
    model = TwoSidesModel(encoder=encoder, num_labels=50, freeze_encoder=True)
    model.train()
    assert not model.encoder.training, "frozen encoder must stay in eval to keep BatchNorm stable"
    assert model.head.training


def test_twosides_model_unfrozen_grads():
    encoder = GNNEncoder(
        node_features=NODE_FEATURE_DIM,
        edge_features=EDGE_FEATURE_DIM,
        hidden_dim=256,
        embedding_dim=128,
        num_layers=4,
    )
    model = TwoSidesModel(encoder=encoder, num_labels=50, freeze_encoder=False)
    enc_grads = {p.requires_grad for p in model.encoder.parameters()}
    assert enc_grads == {True}
