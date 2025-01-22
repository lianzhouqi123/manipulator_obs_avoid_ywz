import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeEmbedding(nn.Module):
    def __init__(self, num_timesteps, embedding_dim):
        super(TimeEmbedding, self).__init__()
        self.embedding = nn.Embedding(num_timesteps, embedding_dim)

    def forward(self, timesteps):
        return self.embedding(timesteps)


class MLPWithTimeEmbedding(nn.Module):
    def __init__(self, output_dim, hidden_dim, timesteps, embedding_dim):
        super(MLPWithTimeEmbedding, self).__init__()
        self.time_embedding = TimeEmbedding(timesteps, embedding_dim)
        self.fc1 = nn.Linear(output_dim + embedding_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, timesteps):
        # 获取时间编码嵌入向量
        time_embed = self.time_embedding(timesteps)

        # 将输入数据和时间编码嵌入向量拼接
        x = torch.cat([x, time_embed], dim=-1)

        # 通过 MLP 网络
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.tanh(self.fc3(x))
        return x


if __name__ == "__main__":
    x = torch.randn(10, 32)
    t = torch.randint(0, 1000, (10,))
    model = MLPWithTimeEmbedding(32, 128, 1000, 128)
    y = model(x, t)
    print(y.shape)