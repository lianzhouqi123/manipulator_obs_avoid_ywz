import math as m
import numpy as np
import matplotlib.pyplot as plt
from developsuit.envs.single_arm_obsavoid import SingleArmObsAvoid
from developsuit.utils.kine import *
from developsuit.utils.transform_utils import *


def stay():

    arm_pos = my_env.arm_qpos
    # 动车，让臂保持位置
    for ii in range(1000):
        arm_pos += np.array([1, 1, 1, 1, 1, 1])/1000 * 10
        my_env.robots_ctrl(joints=arm_pos)
        my_env.physics_step()

        if ii == 200:
            a = 1
            my_env.init_env()
        if ii == 400:
            a = 1
            my_env.init_env()


# 初始化机械臂关节控制程序
show_mode = "show"
# show_mode = "no_show"
my_env = SingleArmObsAvoid(show_mode=show_mode)
my_env.init_env()

stay()
