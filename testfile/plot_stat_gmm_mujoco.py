import time
import numpy as np
from developsuit.DRL_utils.GMM.gmm import GMM_model
from developsuit.envs.arm7d.env_stat_2 import Env
from developsuit.DRL_utils.GMM.gmm_condition import conditional_gmm, GaussianMixture
from developsuit.DRL_utils.GMM.plot_gmm_obs_env import Env_gmm_plot

my_color_map = np.array([
    # [1.0, 0.0, 0.0],  # 红色
    [0.0, 1.0, 0.0],  # 绿色
    [0.0, 0.0, 1.0],  # 蓝色
    # [1.0, 1.0, 0.0],  # 黄色
    [1.0, 0.0, 1.0],  # 粉红色
    [0.0, 1.0, 1.0],  # 青色
    [0.5, 0.0, 0.0],  # 深红色
    [0.0, 0.5, 0.0],  # 深绿色
    [0.0, 0.0, 0.5],  # 深蓝色
])


def cal_gmm_goal(gmm, env, goal_num):
    # 生成样本
    envinfo_norm, _ = gmm.sample(goal_num)
    envinfo_norm = np.clip(envinfo_norm, -1, 1)
    goal_norm = envinfo_norm[:, 0:3]
    goal = env.goal_from_norm(goal_norm)

    return goal


def cal_gmm_obstacle(gmm, env, goal, obs_num):
    assert goal.size == 3
    goal = goal.reshape([3])
    info_norm = env.env_info2norm(np.hstack((goal, np.zeros([3]))))
    goal_norm = info_norm.reshape([-1])[0:3]

    # 计算每个goal对应的obs分布
    cond_means, cond_covariances, cond_weights = conditional_gmm(gmm, goal_norm[0, :], np.arange(3))
    n_components = len(cond_weights)
    gmm_cond = GaussianMixture(n_components=n_components, covariance_type='full', random_state=0)

    # 设置条件分布的参数
    gmm_cond.means_ = np.array(cond_means)
    gmm_cond.covariances_ = np.array(cond_covariances)
    gmm_cond.weights_ = cond_weights

    # 生成样本
    obsinfo_norm, _ = gmm_cond.sample(obs_num)
    obsinfo_norm = np.clip(obsinfo_norm, -1, 1)
    obsinfo = env.envinfo_from_norm(np.hstack((np.zeros([3]), obsinfo_norm.reshape([3]))))
    obspos = obsinfo.reshape([-1, 3])

    return obspos


if __name__ == "__main__":
    load_file1 = f"../result/stat/1176/"
    plotepi = None
    # plotepi = 5010
    # plotepi = 20000
    # plotepi = 40000

    env_plot = Env_gmm_plot(show_mode="show")

    env1 = Env()
    gmm1 = GMM_model()
    if plotepi is None:
        gmm1.load_model(load_file=load_file1)
    else:
        gmm1.load_model(load_file=load_file1, name="_" + str(plotepi))

    # [0.3, 0.55], [-0.3, 0.3], [0.1, 0.2]
    # goal1 = np.array([
    #     [0.425, 0.0, 0.15],
    #     [0.525, 0.25, 0.18],
    #     [0.325, -0.25, 0.18],
    #     [0.325, 0.25, 0.12],
    #     [0.525, -0.25, 0.12],
    # ])
    goal1 = np.array([
        [0.425, 0.0, 0.15],
        [0.425, 0.25, 0.15],
        [0.425, -0.25, 0.15],
    ])
    # goal1 = cal_gmm_goal(gmm1.gmm, env1, 3)

    obs_num1 = 200

    env_plot.add_space(env1.goal_space, my_color_map[-3], alpha=0.1)
    env_plot.add_space(env1.rdm_pos_range, my_color_map[-2], alpha=0.1)
    for ii in range(goal1.shape[0]):
        goal2 = goal1[ii]
        obspos1 = cal_gmm_obstacle(gmm1.gmm, env1, goal2, obs_num1)
        color = my_color_map[ii]
        # env_plot.add_point(obspos1, np.array([0.008] * obs_num1), color, alpha=0.3)
        env_plot.add_point(obspos1, [[0.008]] * obs_num1, color, alpha=0.3)
        env_plot.add_point(goal2, [[0.03]], color, alpha=1)

    env_plot.physics_create()
    env_plot.init_env()
    env_plot.physics_step()
    time.sleep(1000)
