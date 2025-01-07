import torch
import numpy as np
from torch import nn
import random
import torch.nn.functional as F


def orthogonal_init(layer, gain=1.0):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0)


def update_linear_schedule(optimizer, epoch, total_num_epochs, initial_lr, min_lr=None):
    """Decreases the learning rate linearly"""
    if min_lr is None:
        min_lr = 0.1 * initial_lr
    lr = max(initial_lr - (initial_lr * (epoch / float(total_num_epochs))), min_lr)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


class QNetwork(nn.Module):
    def __init__(self, act_dim, n_agents, device):
        super(QNetwork, self).__init__()
        self.device = device
        self.n_agents = n_agents
        self.obsz_dim = 180
        self.obsr_dim = 2 * self.n_agents - 2
        self.obsg_dim = 2
        self.obsv_dim = 2
        self.act_dim = act_dim

        self.conv1 = nn.Conv1d(3, 32, kernel_size=5, stride=2)
        self.conv2 = nn.Conv1d(32, 32, kernel_size=3, stride=2)
        self.fcz = nn.Linear(32 * 43, 32)

        self.lstm_hidden_num = 16
        self.lstm_layers = 2
        self.lstm = nn.LSTM(2, self.lstm_hidden_num, self.lstm_layers, batch_first=True)

        self.fc = nn.Linear(32 + 16 + 2 + 2, 128)
        self.out_value = nn.Linear(128, 1)
        self.out_advantage = nn.Linear(128, self.act_dim)

        # orthogonal_init(self.fc1, gain=6d.0)
        # orthogonal_init(self.fc2, gain=6d.0)
        # orthogonal_init(self.fc3, gain=6d.0)
        # orthogonal_init(self.out, gain=0.01)
        # orthogonal_init(self.out_log_std, gain=0.01)

        self.to(self.device)

    def forward(self, x):
        batch_num = x.shape[0]
        obsz = x[:, 0:3 * self.obsz_dim].reshape([-1, 3, self.obsz_dim])
        if self.n_agents > 1:
            obsr = x[:, 3 * self.obsz_dim:3 * self.obsz_dim + self.obsr_dim].reshape([-1, self.n_agents - 1, 2])
        obsg = x[:, 3 * self.obsz_dim + self.obsr_dim:3 * self.obsz_dim + self.obsr_dim + 2]
        obsv = x[:, 3 * self.obsz_dim + self.obsr_dim + 2:3 * self.obsz_dim + self.obsr_dim + 4]

        obsz = F.relu(self.conv1(obsz))
        obsz = F.relu(self.conv2(obsz))
        obsz = obsz.reshape([batch_num, 32 * 43])
        obsz = F.relu(self.fcz(obsz))

        if self.n_agents > 1:
            h0 = torch.zeros(self.lstm_layers, batch_num, self.lstm_hidden_num, device=self.device)
            c0 = torch.zeros(self.lstm_layers, batch_num, self.lstm_hidden_num, device=self.device)
            obsr, _ = self.lstm(obsr, (h0, c0))
            obsr = obsr[:, -1, :].reshape([batch_num, self.lstm_hidden_num])  # 仅要最后一个隐含层的输出
            # obsr = F.relu(obsr)
        else:
            obsr = torch.zeros([batch_num, self.lstm_hidden_num], device=self.device)

        x = torch.cat([obsz, obsr, obsg, obsv], dim=1)
        x = F.relu(self.fc(x))
        value = F.tanh(self.out_value(x))
        advantage = F.tanh(self.out_advantage(x))

        value = value + advantage

        return value


class Policy:
    def __init__(self, act_dim, n_agents, lr, gamma, device):
        self.act_dim = act_dim
        self.lr = lr
        self.gamma = gamma
        self.device = device

        self.Q_1 = QNetwork(self.act_dim, n_agents, device=self.device)
        self.Q_2 = QNetwork(self.act_dim, n_agents, device=self.device)
        self.update_parameters()

        for param in self.Q_2.parameters():
            param.requires_grad = False

        self.optim = torch.optim.Adam(self.Q_1.parameters(), lr=self.lr)

    def select_action(self, obs, eps):
        obs = torch.tensor(obs, dtype=torch.float32, device=self.device)
        n_agents = obs.shape[0]
        with torch.no_grad():
            values = self.Q_2(obs)

        # 依eps随机选数据
        if random.random() <= eps:
            action = np.random.randint(0, self.act_dim, n_agents)
        else:
            action = np.argmax(values.cpu().numpy(), axis=1)

        return action

    def train(self, batch_size, buffer, update_repeats):
        for _ in range(update_repeats):
            obs, action, reward, done, obs_ = buffer.sample(batch_size)
            obs = obs.reshape([batch_size, -1])
            action = action.reshape([batch_size, -1])
            reward = reward.reshape([batch_size])
            done = done.reshape([batch_size])
            obs_ = obs_.reshape([batch_size, -1])

            q_values = self.Q_1(obs)
            with torch.no_grad():
                next_q_values = self.Q_1(obs_)
                next_q_state_values = self.Q_2(obs_)

            q_values = q_values.gather(1, action).squeeze(1)
            next_q_value = next_q_state_values.gather(1, torch.max(next_q_values, 1)[1].unsqueeze(1)).squeeze(1)
            expected_q_value = reward + self.gamma * next_q_value * (1 - done)

            loss = (q_values - expected_q_value.detach()).pow(2).mean()

            self.optim.zero_grad()
            loss.backward()
            self.optim.step()

        self.update_parameters()

    def update_parameters(self):
        self.Q_2.load_state_dict(self.Q_1.state_dict())

    def lr_decay(self, episode, episodes, min_lr=None):
        update_linear_schedule(self.optim, episode, episodes, self.lr, min_lr)

    def save_net(self, save_file):
        torch.save(self.Q_1.state_dict(), f'{save_file}/qnet.pth')

    def load_net(self, save_file):
        Q_path = save_file + "qnet.pth"
        self.Q_1.load_state_dict(torch.load(Q_path, map_location='cuda', weights_only=True))
        self.Q_2.load_state_dict(torch.load(Q_path, map_location='cuda', weights_only=True))

    def prep_training(self):
        self.Q_1.train()
        self.Q_2.train()

    def prep_rollout(self):
        self.Q_1.eval()
        self.Q_2.eval()