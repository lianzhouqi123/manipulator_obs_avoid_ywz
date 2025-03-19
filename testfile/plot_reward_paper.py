import pandas as pd
import matplotlib.pyplot as plt
from developsuit.utils.plot_utils import average_every_n, std_every_n
from datetime import datetime


def plot_reward_paper(load_file_gmm, load_file_nogmm, if_save, show_mode, fix_axis=False):
    save_file = f"../fig/reward/"

    try:
        df = pd.read_csv('{}/reward.csv'.format(load_file_gmm), header=None)
        gmm_list = df.values.reshape(-1)
    except:
        gmm_list = []
    try:
        df = pd.read_csv('{}/reward.csv'.format(load_file_nogmm), header=None)
        nogmm_list = df.values.reshape(-1)
    except:
        nogmm_list = []


    # 图片设置
    plt.rcParams["text.usetex"] = True
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 6.5
    fig, ax = plt.subplots(figsize=(80 / 25.4, 50 / 25.4), dpi=1200)
    fig.subplots_adjust(left=0.15, right=0.95, bottom=0.18, top=0.98)

    # 遍历图形的四个边框，并分别设置它们的线宽
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

    # gmm_list = [x for x in gmm_list if abs(x) <= 5.5e3]
    gmm_list_average = average_every_n(gmm_list, 80, keep_len=True)
    episodes_gmm_list = list(range(len(gmm_list)))

    # ax.plot(episodes_robot_list, robot_list, linewidth=0.5, color=(0, 0.5, 0.8, 0.4))
    line1, = ax.plot(episodes_gmm_list, gmm_list_average, linewidth=0.5, color=(0, 0.5, 0.8), label="with AEG")

    # nogmm_list = [x for x in nogmm_list if abs(x) <= 5e2]
    nogmm_list_average = average_every_n(nogmm_list, 80, keep_len=True)
    # global_list_average = std_every_n(global_list, 100, keep_len=True)
    episodes_nogmm_list = list(range(len(nogmm_list)))

    # ax2 = ax.twinx()
    # ax2.plot(episodes_global_list, global_list, linewidth=0.5, color=(0.13, 0.54, 0.13, 0.4))
    line2, = ax.plot(episodes_nogmm_list, nogmm_list_average, linewidth=0.5, color=(0.13, 0.54, 0.13), label="with UEG")

    plt.legend([line1, line2], [line1.get_label(), line2.get_label()],loc="lower right", frameon=False)

    if fix_axis:
        ax.set_xlim(0, 50000)
        ax.set_xticks([0, 10000, 20000, 30000, 40000, 50000])
        ax.set_ylim(-500, 2000)
        ax.set_yticks([-500, 0, 500, 1000, 1500, 2000])
        # ax2.set_ylim(-50, 100)
        # ax2.set_yticks([-50, -25, 0, 25, 50, 75, 100])
    ax.set_xlabel(r"Episodes")
    ax.set_ylabel(r"Rewards")
    # ax2.set_ylabel(r"Global Agent Reward")

    if save_file is not None and if_save:
        # 文件名
        log_time = datetime.now()
        formatted_log_time = log_time.strftime("%Y-%m-%d %H-%M-%S")
        fig_file_name = save_file + f"reward" + "【" + formatted_log_time + "】.png"
        plt.savefig(fig_file_name, transparent=True, dpi=1200)

    if show_mode == "show":
        plt.show()

    return fig

if __name__ == "__main__":
    load_file_gmm1 = f"../result/gmm/644/"
    load_file_nogmm1 = f"../result/gmm/644-nogmm/"
    # load_file_nogmm1 = f"../result/7d/316/"

    if_save1 = True
    # if_save1 = False

    show_mode1 = "no_show"
    # show_mode1 = "show"

    plot_reward_paper(load_file_gmm1, load_file_nogmm1, if_save1, show_mode1, fix_axis=True)