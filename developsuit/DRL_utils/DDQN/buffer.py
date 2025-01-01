import collections
import random
import torch
import numpy as np


class Buffer:
    def __init__(self, length, device):
        self.buffer = collections.deque(maxlen=length)
        self.device = device

    def update(self, obs, action, reward, done, obs_):
        self.buffer.append((obs, action, reward, done, obs_))

    def sample(self, batch_size):
        n = len(self.buffer)
        idx = random.sample(range(n), batch_size)
        obs_batch, action_batch, reward_batch, done_batch, obs__batch = [], [], [], [], []
        for ii in idx:
            data = self.buffer[ii]
            obs, action, reward, done, obs_ = data
            obs_batch.append(obs)
            action_batch.append(action)
            reward_batch.append(reward)
            done_batch.append(done)
            obs__batch.append(obs_)

        obs_batch = torch.tensor(np.vstack(obs_batch), dtype=torch.float32, device=self.device)
        action_batch = torch.tensor(action_batch, dtype=torch.int64, device=self.device)
        reward_batch = torch.tensor(reward_batch, dtype=torch.float32, device=self.device)
        done_batch = torch.tensor(np.hstack(done_batch), dtype=torch.float32, device=self.device)
        obs__batch = torch.tensor(np.vstack(obs__batch), dtype=torch.float32, device=self.device)

        return obs_batch, action_batch, reward_batch, done_batch, obs__batch

    def reset(self):
        self.buffer.clear()
