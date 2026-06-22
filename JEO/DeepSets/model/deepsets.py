import torch
import torch.nn as nn


# ==============================
# Phi MLP
# ==============================
class PhiMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, hidden_dim, activation='relu'):
        super().__init__()

        dims = [input_dim] + hidden_dims + [hidden_dim]
        layers = []

        act = {
            'relu': nn.ReLU(),
            'tanh': nn.Tanh(),
            'sigmoid': nn.Sigmoid(),
            'leakyrelu': nn.LeakyReLU(0.1)
        }

        for i in range(len(dims)-1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            if i < len(dims)-2:
                layers.append(act[activation])

        self.net = nn.Sequential(*layers)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


# ==============================
# Rho MLP
# ==============================
class RhoMLP(nn.Module):
    def __init__(self, hidden_dim, hidden_dims, out_dim, activation='relu'):
        super().__init__()

        dims = [hidden_dim] + hidden_dims + [out_dim]
        layers = []

        act = {
            'relu': nn.ReLU(),
            'tanh': nn.Tanh(),
            'sigmoid': nn.Sigmoid(),
            'leakyrelu': nn.LeakyReLU(0.1)
        }

        for i in range(len(dims)-1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            if i < len(dims)-2:
                layers.append(act[activation])

        self.net = nn.Sequential(*layers)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, h):
        return self.net(h).squeeze(-1)


# ==============================
# DeepSets 主体（含 pooling）
# ==============================
class DeepSetsNewsvendor(nn.Module):
    def __init__(self,
                 input_dim,
                 phi_hidden,
                 hidden_dim,
                 rho_hidden,
                 out_dim,
                 pooling="sum"):
        super().__init__()

        self.pooling = pooling

        self.phi = PhiMLP(input_dim, phi_hidden, hidden_dim)
        self.rho = RhoMLP(hidden_dim, rho_hidden, out_dim)

    def forward(self, X_pad, mask):
        h_ij = self.phi(X_pad)        # (B, max_n, H)
        mask_exp = mask.unsqueeze(-1)

        # ---- pooling ----
        if self.pooling == "sum":
            h_i = (h_ij * mask_exp).sum(dim=1)

        elif self.pooling == "mean":
            h_i = (h_ij * mask_exp).sum(dim=1)
            h_i = h_i / (mask.sum(dim=1, keepdim=True) + 1e-8)

        elif self.pooling == "sum_sqrt_n":
            h_i = (h_ij * mask_exp).sum(dim=1)
            h_i = h_i / torch.sqrt(mask.sum(dim=1, keepdim=True) + 1e-8)

        else:
            raise ValueError(f"Unknown pooling method: {self.pooling}")

        return self.rho(h_i)
