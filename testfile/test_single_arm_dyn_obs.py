import math as m
import numpy as np
import matplotlib.pyplot as plt
from developsuit.envs.dynamic.single_arm_dynobs import SingleArmDynObs
from developsuit.utils.kine import *
from developsuit.utils.transform_utils import *


def stay():
    rdm_pos_range = np.array([[0.25, 0.65],
                              [-0.4, 0.4],
                              [1.00, 1.1], ])
    rdm_size_range = np.array([[0.03, 0.03], ])
    my_env.obstacle_arena.set_property(rdm_pos_range=rdm_pos_range, rdm_size_range=rdm_size_range)
    # my_env.physics_create()
    my_env.init_env()

    # 动车，让臂保持位置
    for ii in range(1000):
        # arm_pos += np.array([6d, 6d, 6d, 6d, 6d, 6d, 6d])/1000 * 10
        # my_env.robots_ctrl(joints=arm_pos)
        arm_step = np.ones([7]) * 0.03
        my_env.robots_ctrl(joint_steps=arm_step)
        my_env.physics_step()

        # if ii == 200:
        #     a = 1
        #     my_env.physics_create()
        #     my_env.init_env()

        # if ii == 400:
        #     a = 6d
        #     my_env.init_env()


# 初始化机械臂关节控制程序
show_mode = "show"
# show_mode = "no_show"
my_env = SingleArmDynObs(show_mode=show_mode, obstacle_have=True, obstacle_size_mode="rdm")

stay()
