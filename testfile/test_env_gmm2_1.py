import math as m
import time

import numpy as np
import matplotlib.pyplot as plt
from developsuit.envs.env_gmm_2_1 import Env
from developsuit.utils.kine import *
from developsuit.utils.transform_utils import *
# yong lai jie tu


# 初始化机械臂关节控制程序
show_mode = "show"
# show_mode = "no_show"
my_env = Env(show_mode=show_mode)
# envinfo_norm = np.array([0.0, 0., 0.0, -0.3, 0., 0.65, 0.8])
envinfo_norm = np.array([0.0, 0., 0.0, 0.5, -0.5, -0.9, -0.5])
my_env.reset(env_info=envinfo_norm)
my_env.physics_step()
time.sleep(1000)
