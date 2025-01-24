import numpy as np
from collections import deque


class Buffer_gmm2:
    def __init__(self, max_epi, data_size, buffer_save_1epi_max=None):
        # 把一个回合的放在一起，一丢丢一个回合的
        self.buffer_save_1epi_max = buffer_save_1epi_max
        self.max_epi = int(max_epi)
        self.data_size = data_size
        self.data_all, self.label_all = deque(maxlen=self.max_epi), deque(maxlen=self.max_epi)

        self.data_num_all = deque(maxlen=self.max_epi)
        self.real_data_num_all = deque(maxlen=self.max_epi)

    def insert(self, buffer_all):
        # data: [len, dis_inputs_size]
        # label: [len, 1]
        data, label = np.array([]).reshape([-1, self.data_size]), np.array([]).reshape([-1, 1])
        for ii in range(len(buffer_all)):
            buffer = buffer_all[ii]
            if len(buffer["data"]) > 0:
                assert buffer["data"].shape[0] == buffer["label"].shape[0]
                data_ii = buffer["data"]
                label_ii = buffer["label"]
                if self.buffer_save_1epi_max is not None:
                    if data_ii.shape[0] > self.buffer_save_1epi_max:
                        row_indices = np.random.choice(data_ii.shape[0], size=self.buffer_save_1epi_max, replace=False)
                        data_ii = data_ii[row_indices]
                        label_ii = label_ii [row_indices]

                data = np.vstack((data, data_ii))
                label = np.vstack((label, label_ii))

        self.data_all.append(data)
        self.label_all.append(label)

        self.data_num_all.append(data.shape[0])
        self.real_data_num_all.append(np.sum(label))

    @property
    def data(self):
        if len(self.data_all) == 0:
            return np.array([]).reshape([-1, self.data_size])
        else:
            return np.vstack(self.data_all)

    @property
    def label(self):
        if len(self.label_all) == 0:
            return np.array([]).reshape([-1, 1])
        else:
            return np.vstack(self.label_all)

    @property
    def data_num(self):
        return sum(self.data_num_all)

    @property
    def real_data_num(self):
        return sum(self.real_data_num_all)
