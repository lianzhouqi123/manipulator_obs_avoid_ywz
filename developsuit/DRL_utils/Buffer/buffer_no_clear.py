import torch
import numpy as np


class Buffer:
    def __init__(self, max_data_num):
        self.critic_obs, self.obs, self.values, self.returns, self.rewards, self.dones, \
            self.actions, self.action_log_probs, self.action_norms \
            = (np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([]),
               np.array([]), np.array([]), np.array([]))
        self.max_data_num = max_data_num

    def insert(self, buffer_all):
        if self.obs.size == 0:
            buffer = buffer_all[0]
            self.obs = self.obs.reshape((0, ) + buffer["obs"].shape[1:])
            self.critic_obs = self.critic_obs.reshape((0,) + buffer["critic_obs"].shape[1:])
            self.actions = self.actions.reshape((0,) + buffer["actions"].shape[1:])
            self.action_log_probs = self.action_log_probs.reshape((0,) + buffer["action_log_probs"].shape[1:])
            self.action_norms = self.action_norms.reshape((0, ) + buffer["action_norms"].shape[1:])
            self.values = self.values.reshape((0, ) + buffer["values"].shape[1:])
            self.returns = self.returns.reshape((0, ) + buffer["returns"].shape[1:])
            self.rewards = self.rewards.reshape((0, ) + buffer["rewards"].shape[1:])
            self.dones = self.dones.reshape((0, ) + buffer["dones"].shape[1:])

        for ii in range(len(buffer_all)):
            buffer = buffer_all[ii]
            self.obs = np.concatenate((self.obs, buffer["obs"]), axis=0)
            self.critic_obs = np.concatenate((self.critic_obs, buffer["critic_obs"]), axis=0)
            self.actions = np.concatenate((self.actions, buffer["actions"]), axis=0)
            self.action_log_probs = np.concatenate((self.action_log_probs, buffer["action_log_probs"]), axis=0)
            self.action_norms = np.concatenate((self.action_norms, buffer["action_norms"]), axis=0)
            self.values = np.concatenate((self.values, buffer["values"]), axis=0)
            self.returns = np.concatenate((self.returns, buffer["returns"]), axis=0)
            self.rewards = np.concatenate((self.rewards, buffer["rewards"]), axis=0)
            self.dones = np.concatenate((self.dones, buffer["dones"]), axis=0)

        self.obs = self.obs[-self.max_data_num:]
        self.critic_obs = self.critic_obs[-self.max_data_num:]
        self.actions = self.actions[-self.max_data_num:]
        self.action_log_probs = self.action_log_probs[-self.max_data_num:]
        self.action_norms = self.action_norms[-self.max_data_num:]
        self.values = self.values[-self.max_data_num:]
        self.returns = self.returns[-self.max_data_num:]
        self.rewards = self.rewards[-self.max_data_num:]
        self.dones = self.dones[-self.max_data_num:]

    def mpl_generator(self, advantages, num_mini_batch, mini_batch_size):
        episode_length, n_rollout_threads, num_agents = self.obs.shape[0:3]
        batch_size = n_rollout_threads * episode_length * num_agents

        rand = torch.randperm(batch_size).numpy()
        sampler = [rand[i * mini_batch_size:(i + 1) * mini_batch_size] for i in range(num_mini_batch)]

        obs = self.obs.reshape(-1, *self.obs.shape[3:])
        actions = self.actions.reshape(-1, self.actions.shape[-1])
        action_log_probs = self.action_log_probs.reshape(-1, self.action_log_probs.shape[-1])
        action_norms = self.action_norms.reshape(-1, self.action_norms.shape[-1])
        critic_obs = self.critic_obs.reshape(-1, *self.critic_obs.shape[3:])
        returns = self.returns.reshape(-1, 1)
        advantages = advantages.reshape(-1, 1)

        for indices in sampler:
            critic_obs_b = critic_obs[indices]
            obs_b = obs[indices]
            actions_b = actions[indices]
            return_b = returns[indices]
            old_action_log_probs_b = action_log_probs[indices]
            action_norms_b = action_norms[indices]
            adv_targ = advantages[indices]

            yield critic_obs_b, obs_b, actions_b, return_b, old_action_log_probs_b, action_norms_b, adv_targ

    @property
    def data_num(self):
        return self.obs.shape[0]
