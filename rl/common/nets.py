import torch.nn as nn


def mlp(in_dim, hidden, out_dim, layernorm=False, activation=nn.ReLU):
    layers = []
    for h in hidden:
        layers += [nn.Linear(in_dim, h)] + ([nn.LayerNorm(h)] if layernorm else []) + [activation()]
        in_dim = h
    return nn.Sequential(*layers, nn.Linear(in_dim, out_dim))
