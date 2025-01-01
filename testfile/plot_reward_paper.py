import pandas as pd
import matplotlib.pyplot as plt
from developsuit.utils.plot_utils import average_every_n, std_every_n
from datetime import datetime


def plot_reward_paper(load_file, if_save, show_mode, fix_axis=False):
    save_file = f"../fig/reward_paper/"

    try:
        df_l = pd.read_csv('{}/reward_pl_robot.csv'.format(load_file), header=None)
        robot_list = df_l.values.reshape(-1)
    except:
        robot_list = []
    try:
        df_g = pd.read_csv('{}/reward_pl_global.csv'.format(load_file), header=None)
        global_list = df_g.values.reshape(-1)
    except:
        global_list = []


    # 图片设置
    plt.rcParams["text.usetex"] = True
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 6.5
    fig, ax = plt.subplots(figsize=(88 / 25.4, 50 / 25.4), dpi=1200)
    fig.subplots_adjust(left=0.16, right=0.85, bottom=0.18, top=0.98)

    # 遍历图形的四个边框，并分别设置它们的线宽
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

    robot_list = [x for x in robot_list if abs(x) <= 5.5e3]
    robot_list_average = average_every_n(robot_list, 50, keep_len=True)
    episodes_robot_list = list(range(len(robot_list)))

    # ax.plot(episodes_robot_list, robot_list, linewidth=0.5, color=(0, 0.5, 0.8, 0.4))
    line1, = ax.plot(episodes_robot_list, robot_list_average, linewidth=0.5, color=(0, 0.5, 0.8), label="Local Agent")

    global_list = [x for x in global_list if abs(x) <= 5e2]
    global_list_average = average_every_n(global_list, 50, keep_len=True)
    # global_list_average = std_every_n(global_list, 100, keep_len=True)
    episodes_global_list = list(range(len(global_list)))

    ax2 = ax.twinx()
    # ax2.plot(episodes_global_list, global_list, linewidth=0.5, color=(0.13, 0.54, 0.13, 0.4))
    line2, = ax2.plot(episodes_global_list, global_list_average, linewidth=0.5, color=(0.13, 0.54, 0.13), label="Global Agent")

    plt.legend([line1, line2], [line1.get_label(), line2.get_label()],loc="lower right", frameon=False)

    if fix_axis:
        ax.set_xlim(0, 4000)
        ax.set_xticks([0, 1000, 2000, 3000, 4000])
        # ax.set_ylim(-5000, 1000)
        # ax.set_yticks([-5000, -4000, -3000, -2000, -1000, 0, 1000])
        ax.set_ylim(-1500, 500)
        ax.set_yticks([-1500, -1000, -500, 0, 500])
        ax2.set_ylim(-50, 100)
        ax2.set_yticks([-50, -25, 0, 25, 50, 75, 100])
    ax.set_xlabel(r"Episodes")
    ax.set_ylabel(r"Local Agent Reward")
    ax2.set_ylabel(r"Global Agent Reward")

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
    load_file1 = f"../result/14/1435-thrd-flex/"

    if_save1 = True
    # if_save1 = False

    show_mode1 = "no_show"
    # show_mode1 = "show"

    plot_reward_paper(load_file1, if_save1, show_mode1, fix_axis=True)