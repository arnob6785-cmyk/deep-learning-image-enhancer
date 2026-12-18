import torch
import torch.nn as nn


class ResidualSRCNN(nn.Module):

    def __init__(self):
        super(ResidualSRCNN, self).__init__()

        self.conv1 = nn.Conv2d(
            3, 64, kernel_size=9, padding=4
        )
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            64, 32, kernel_size=1
        )
        self.relu2 = nn.ReLU(inplace=True)

        self.conv3 = nn.Conv2d(
            32, 3, kernel_size=5, padding=2
        )

        # Start with zero residual
        nn.init.zeros_(self.conv3.weight)
        nn.init.zeros_(self.conv3.bias)

    def forward(self, x):

        residual = self.conv1(x)
        residual = self.relu1(residual)

        residual = self.conv2(residual)
        residual = self.relu2(residual)

        residual = self.conv3(residual)

        return x + residual


if __name__ == "__main__":

    model = ResidualSRCNN()
    sample = torch.randn(1, 3, 64, 64)
    output = model(sample)

    print("Residual SRCNN created successfully!")
    print("Input shape:", sample.shape)
    print("Output shape:", output.shape)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print("Total parameters:", total_params)
