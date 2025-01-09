import torch.nn as nn


def orthogonal_init(layer, gain=1.0):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0)


class Generator(nn.Module):
    def __init__(self, input_size, output_size, device):
        super(Generator, self).__init__()
        self.input_size = input_size
        self.device = device

        self.fc1 = nn.Linear(input_size, 64)
        self.act1 = nn.LeakyReLU(0.2)

        self.fc2 = nn.Linear(64, 128)
        self.bn2 = nn.BatchNorm1d(128, 0.8)
        self.act2 = nn.LeakyReLU(0.2)

        self.fc3 = nn.Linear(128, 128)
        self.bn3 = nn.BatchNorm1d(128, 0.8)
        self.act3 = nn.LeakyReLU(0.2)

        self.out = nn.Linear(128, output_size)
        self.act4 = nn.Tanh()

        orthogonal_init(self.fc1, gain=1.0)
        orthogonal_init(self.fc2, gain=1.0)
        orthogonal_init(self.fc3, gain=1.0)
        orthogonal_init(self.out, gain=0.01)

        self.to(self.device)

    def forward(self, z):
        z = self.act1(self.fc1(z))
        z = self.act2(self.bn2(self.fc2(z)))
        z = self.act3(self.bn3(self.fc3(z)))
        z = self.act4(self.out(z))

        return z


class Discriminator(nn.Module):
    def __init__(self, input_size, device):
        super(Discriminator, self).__init__()
        self.input_size = input_size
        self.device = device

        self.fc1 = nn.Linear(input_size, 128)
        self.act1 = nn.LeakyReLU(0.2)
        self.fc2 = nn.Linear(128, 64)
        self.act2 = nn.LeakyReLU(0.2)
        self.fc3 = nn.Linear(64, 1)

        orthogonal_init(self.fc1, gain=1.0)
        orthogonal_init(self.fc2, gain=1.0)
        orthogonal_init(self.fc3, gain=1.0)

        self.to(self.device)

    def forward(self, x):
        x = self.act1(self.fc1(x))
        x = self.act2(self.fc2(x))
        x = self.fc3(x)

        return x