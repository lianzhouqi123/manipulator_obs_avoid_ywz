from developsuit.assets.bodies.obstacle.obstacle_cylinder_nomove import Obstacle
import numpy as np
import numpy.random as rdm
import math as m


class Fix_Obs:
    def __init__(self, arena):
        self.arena = arena
        self.obs_num = 1

        self.obstacles = []
        self.obs_sizes = []
        self.obs_poses = np.array([
            [0.3, 0, 0.3],
                                   ], dtype=np.double)

        # rdm_range = [[rmin, rmax]]
        self.rdm_range = np.array([[0.05, 0.1], ])

    def reset(self):
        self.obstacle_detach()

        self.obstacles = [Obstacle(self.arena) for _ in range(self.obs_num)]
        self.obs_sizes = []

    def obstacle_create(self):
        rdm_range = self.rdm_range
        for ii in range(self.obs_num):
            r = rdm.uniform(low=rdm_range[0, 0], high=rdm_range[0, 1])
            size = np.array([r])
            self.obs_sizes.append(size)
            self.obstacles[ii].obstacle_create(size)

        self.obstacle_set_pos()

    def obstacle_detach(self):
        for obs in self.obstacles:
            obs.body.mjcf_model.detach()

    def obstacle_set_pos(self):
        for ii in range(self.obs_num):
            pos = self.obs_poses[ii]
            self.obstacles[ii].set_pos(pos)
