import torch
import torch.nn as nn

class Decoder(nn.Module):
    def __init__(self,d_model=200,out_dim=200):
        super().__init__()
        self.mlp=nn.Sequential(
            nn.Linear(d_model, 512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, out_dim)
            )

    def forward(self,x):
        x=self.mlp(x)
        return x