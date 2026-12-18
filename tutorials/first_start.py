import os
import torch
import matplotlib.pyplot as plt
from torch import nn

class NeuralNetwork(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(1, 2),
            nn.ReLU(),
            nn.Linear(2, 2),
            nn.ReLU(),
            nn.Linear(2, 1),
        )
        
    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        
        return logits

device = 'cpu'
model = NeuralNetwork().to(device)


for name, param in model.named_parameters():
    print(f"layer: {name} | Size {param.size()} | Values: {param} \n")