import numpy as np
from collections import deque


class Buffer_reward_long:
    def __init__(self, max_epi):
        # 把一个回合的放在一起，一丢丢一个回合的
        self.max_epi = int(max_epi)
        self.data_all = deque(maxlen=self.max_epi)
        self.data_num_all = deque(maxlen=self.max_epi)
        self.data_median = 0.

    def insert(self, data_all):
        # data: [len]
        data = np.array([])
        for ii in range(len(data_all)):
            if len(data_all[ii]) > 0:
                data_ii = data_all[ii]
                data = np.hstack((data, data_ii))
        self.data_all.append(data)

        self.data_num_all.append(data.shape[0])

        self.data_median = np.median(self.data)

    @property
    def data(self):
        if len(self.data_all) == 0:
            return np.array([]).reshape([1])
        else:
            return np.hstack(self.data_all)

    @property
    def data_num(self):
        return sum(self.data_num_all)
