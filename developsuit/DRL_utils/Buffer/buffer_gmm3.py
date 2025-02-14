import numpy as np
from collections import deque


class Buffer_gmm3:
    def __init__(self, data_size, half_DR, half_timestep, decay_halftime_DR, decay_rate_time=0.5,
                 buffer_save_1epi_max=None):
        # 把一个回合的放在一起，一丢丢一个回合的
        self.buffer_save_1epi_max = buffer_save_1epi_max
        self.data_size = data_size
        self.data = np.array([]).reshape([-1, self.data_size])
        self.difficult_rate = np.array([]).reshape([-1, 1])
        self.data_timestep = np.array([]).reshape([-1, 1])

        # 难度衰变概率
        self.half_DR = half_DR
        self.decay_halftime_DR = decay_halftime_DR  # half_DR处的半衰期
        self.decay_rate_DR = 0.5 ** (1 / self.decay_halftime_DR)  # half_DR处的每一步存活概率
        self.a_DR = (1 - self.decay_rate_DR) / self.half_DR ** 2

        # 时间衰变概率
        self.buffer_time = 0
        self.half_timestep = int(half_timestep)
        self.decay_rate_time = decay_rate_time  # t步后剩decay_rate这么多
        self.decay_rate_time_step = self.decay_rate_time ** (1 / self.half_timestep)

    def insert(self, buffer_all):
        # data: [len, dis_inputs_size]
        # label: [len, 1]
        for ii in range(len(buffer_all)):
            buffer = buffer_all[ii]
            if len(buffer["data"]) > 0:
                assert buffer["data"].shape[0] == buffer["difficult_rate"].shape[0]
                data_ii = buffer["data"]
                difficult_rate_ii = buffer["difficult_rate"]
                timestep_ii = np.array([self.buffer_time] * buffer["data"].shape[0]).reshape([-1, 1])
                if self.buffer_save_1epi_max is not None:
                    if data_ii.shape[0] > self.buffer_save_1epi_max:
                        row_indices = np.random.choice(data_ii.shape[0], size=self.buffer_save_1epi_max, replace=False)
                        data_ii = data_ii[row_indices]
                        difficult_rate_ii = difficult_rate_ii[row_indices]
                        timestep_ii = timestep_ii[row_indices]

                self.data = np.vstack((self.data, data_ii))
                self.difficult_rate = np.vstack((self.difficult_rate, difficult_rate_ii))
                self.data_timestep = np.vstack((self.data_timestep, timestep_ii))

    def forget(self, good_DR_rate_low, good_DR_rate_high):
        # 半衰的形式 exp(-ln2/n*t) 保存的概率
        DR = self.difficult_rate.reshape([-1])
        DR_rate = np.ones([DR.shape[0]], dtype=np.float32)
        # DR_rate[DR > good_DR_rate_high] = np.exp(
        #     np.abs(DR[DR > good_DR_rate_high] - good_DR_rate_high) / self.half_DR * np.log(self.decay_rate))
        # DR_rate[DR < good_DR_rate_low] = np.exp(
        #     np.abs(DR[DR < good_DR_rate_low] - good_DR_rate_low) / self.half_DR * np.log(self.decay_rate))
        # time_rate = np.exp(
        #     np.abs(self.data_timestep.reshape([-1]) - self.buffer_time) / self.half_timestep * np.log(self.decay_rate))

        DR_rate[DR > good_DR_rate_high] = 1 - self.a_DR * (DR[DR > good_DR_rate_high] - good_DR_rate_high) ** 2
        DR_rate[DR < good_DR_rate_low] = 1 - self.a_DR * (DR[DR < good_DR_rate_low] - good_DR_rate_low) ** 2
        DR_rate[DR > good_DR_rate_high + self.half_DR] = 0.0
        DR_rate[DR < good_DR_rate_low - self.half_DR] = 0.0
        save_rate = DR_rate * self.decay_rate_time_step
        rdm_idx = np.random.rand(save_rate.shape[0])
        save_idx = rdm_idx < save_rate

        self.data = self.data[save_idx]
        self.difficult_rate = self.difficult_rate[save_idx]
        self.data_timestep = self.data_timestep[save_idx]

    @property
    def data_num(self):
        return self.data.shape[0]

    @property
    def DR_mean(self):
        if self.data_num == 0:
            return 0
        else:
            return np.mean(self.difficult_rate)
