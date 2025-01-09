import random
import torch
import numpy as np


class Buffer_gan:
    def __init__(self, max_len, data_size):
        self.data, self.label = np.array([]).reshape([-1, data_size]), np.array([]).reshape([-1, 1])
        self.max_len = int(max_len)

    def insert(self, buffer_all):
        # data: [len, dis_inputs_size]
        # label: [len, 1]
        for ii in range(len(buffer_all)):
            buffer = buffer_all[ii]
            if len(buffer["data"]) > 0:
                self.data = np.vstack((self.data, buffer["data"]))
                self.label = np.vstack((self.label, buffer["label"]))

        if self.data.shape[0] > self.max_len:
            self.data = self.data[-self.max_len:]
        if self.label.shape[0] > self.max_len:
            self.label = self.label[-self.max_len:]

    def sample_from_buffer(self, batch_size):
        random_index = random.sample(list(range(self.data.shape[0])), batch_size)

        data = self.data[random_index]
        label = self.label[random_index]

        return data, label

    @property
    def data_num(self):
        return self.data.shape[0]

    @property
    def real_data_num(self):
        return np.sum(self.label.reshape([-1]))
