import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from developsuit.DRL_utils.GMM.gmm import GMM_model
from developsuit.envs.env_gmm_2_1 import Env
from developsuit.DRL_utils.GMM.gmm_condition import conditional_gmm, GaussianMixture


def plot_gmm_obstacle(gmm, env, goal, obs_num, show_mode, save_file=None, fix_axis=False):
    goal = goal.reshape([-1, 3])
    goal_norm = env.goal_norm(goal)

    # 图片设置
    plt.rcParams["text.usetex"] = True
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 6.5
    fig = plt.figure()
    # fig = plt.figure(figsize=(88 / 25.4, 50 / 25.4))
    # fig.subplots_adjust(left=0.16, right=0.85, bottom=0.18, top=0.93)

    # 添加三维坐标轴
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=15, azim=-105)

    # # 遍历图形的四个边框，并分别设置它们的线宽
    # for spine in ax.spines.values():
    #     spine.set_linewidth(1.0)

    for ii in range(goal.shape[0]):
        # 计算每个goal对应的obs分布
        cond_means, cond_covariances, cond_weights = conditional_gmm(gmm, goal_norm[ii, :], np.arange(3))
        n_components = len(cond_weights)
        gmm_cond = GaussianMixture(n_components=n_components, covariance_type='full', random_state=0)

        # 设置条件分布的参数
        gmm_cond.means_ = np.array(cond_means)
        gmm_cond.covariances_ = np.array(cond_covariances)
        gmm_cond.weights_ = cond_weights

        # 生成样本
        obsinfo_norm, _ = gmm_cond.sample(obs_num)
        obsinfo_norm = np.clip(obsinfo_norm, -1, 1)
        obsinfo = env.obsinfo_from_norm(obsinfo_norm)

        color = np.random.rand(3)
        ax.scatter([goal[ii, 0]], [goal[ii, 1]], [goal[ii, 2]], c=color)
        ax.scatter(obsinfo[:, 0], obsinfo[:, 1], obsinfo[:, 2], c=np.vstack([color] * obs_num), alpha=0.4, s=1)


    if fix_axis:
        ax.set_xlim(0, 1.)
        # ax.set_xticks([0, 1000, 2000, 3000, 4000])
        ax.set_ylim(-0.5, 0.5)
        # ax.set_yticks([-5000, -4000, -3000, -2000, -1000, 0, 1000])
        ax.set_zlim(0, 1.)
        # ax.set_zticks([-1500, -1000, -500, 0, 500])
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    if save_file is not None:
        # 文件名
        log_time = datetime.now()
        formatted_log_time = log_time.strftime("%Y-%m-%d %H-%M-%S")
        fig_file_name = save_file + f"obstacle" + "【" + formatted_log_time + "】.png"
        plt.savefig(fig_file_name, transparent=True, dpi=1200)

    if show_mode == "show":
        plt.show()

    return fig

if __name__ == "__main__":
    load_file1 = f"../result/gmm/602/"

    save_file1 = f"../fig/gmm_obs/"
    save_file1 = None

    show_mode1 = "no_show"
    show_mode1 = "show"

    env1 = Env()
    gmm1 = GMM_model()
    gmm1.load_model(load_file=load_file1)
    goal1 = np.array([[0.6, 0.0, 0.45],
                      [0.7, 0.2, 0.6],
                      [0.5, -0.2, 0.3], ])
    obs_num1 = 1000

    plot_gmm_obstacle(gmm1.gmm, env1, goal1, obs_num1, show_mode1, save_file1, fix_axis=True)