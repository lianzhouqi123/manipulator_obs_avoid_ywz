import time
import numpy as np
from developsuit.DRL_utils.GMM.gmm import GMM_model
from developsuit.envs.env_gmm_2_1 import Env
from developsuit.DRL_utils.GMM.gmm_condition import conditional_gmm, GaussianMixture
from developsuit.DRL_utils.GMM.plot_gmm_obs_env import Env_gmm_plot

my_color_map = np.array([
    [1.0, 0.0, 0.0],  # 红色
    [0.0, 1.0, 0.0],  # 绿色
    [0.0, 0.0, 1.0],  # 蓝色
    [1.0, 1.0, 0.0],  # 黄色
    [1.0, 0.0, 1.0],  # 粉红色
    [0.0, 1.0, 1.0],  # 青色
    [0.5, 0.0, 0.0],  # 深红色
    [0.0, 0.5, 0.0],  # 深绿色
    [0.0, 0.0, 0.5],  # 深蓝色
    [0.5, 0.5, 0.5]  # 灰色
])


def cal_gmm_goal(gmm, env, goal_num):
    # 生成样本
    envinfo_norm, _ = gmm.sample(goal_num)
    envinfo_norm = np.clip(envinfo_norm, -1, 1)
    goal_norm = envinfo_norm[:, 0:3]
    goal = env.goal_from_norm(goal_norm)

    return goal


if __name__ == "__main__":
    load_file1 = f"../result/gmm/644/"
    plotepi = None
    # plotepi = 5010
    # plotepi = 15000
    # plotepi = 40000

    env_plot = Env_gmm_plot(show_mode="show")

    env1 = Env()
    gmm1 = GMM_model()
    if plotepi is None:
        gmm1.load_model(load_file=load_file1)
    else:
        gmm1.load_model(load_file=load_file1, name="_" + str(plotepi))
    goal_num1 = 500

    goal1 = cal_gmm_goal(gmm1.gmm, env1, goal_num1)
    color = my_color_map[0]
    env_plot.add_point(goal1, [[0.008]] * goal_num1, color, alpha=0.3)
    env_plot.add_space(env1.goal_space, color, alpha=0.1)

    env_plot.physics_create()
    env_plot.init_env()
    env_plot.physics_step()
    time.sleep(1000)
