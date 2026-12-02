import pandas as pd
import matplotlib.pyplot as plt
from developsuit.utils.plot_utils import average_every_n, std_every_n
from datetime import datetime
import numpy as np


# my_color_map = np.array([
#     [0.894, 0.792, 0.851],  # 淡粉色
#     [0.741, 0.882, 0.796],  # 淡绿色
#     [0.796, 0.824, 0.945],  # 淡蓝色
#     [0.988, 0.867, 0.714],  # 淡橙色
#     [0.831, 0.796, 0.945],  # 淡紫色
#     [0.992, 0.859, 0.933],  # 淡玫瑰色
#     [0.792, 0.945, 0.906],  # 淡青绿色
#     [0.945, 0.886, 0.792],  # 淡米色
#     [0.867, 0.867, 0.867],  # 淡灰色
#     [0.824, 0.945, 0.792]   # 淡黄绿色
# ])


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
])
alpha = 0.8

def plot_have_data_num(load_file_list, if_save, show_mode, label_list=None, fix_axis=False):
    save_file = f"../fig/gmm_data_num/"

    robot_list_all = []
    for ii in range(len(load_file_list)):
        load_file = load_file_list[ii]
        try:
            df_l = pd.read_csv('{}/have_data_num.csv'.format(load_file), header=None)
            robot_list_ii = df_l.values.reshape(-1)
        except:
            robot_list_ii = []
        robot_list_all.append(robot_list_ii)
    # robot_list_all2 = []
    # for ii in range(len(load_file_list)):
    #     load_file = load_file_list[ii]
    #     try:
    #         df_l = pd.read_csv('{}/buffer_gmm_num_epi.csv'.format(load_file), header=None)
    #         robot_list_ii2 = df_l.values.reshape(-1)
    #     except:
    #         robot_list_ii2 = []
    #     robot_list_all2.append(robot_list_ii2)

    # 图片设置
    plt.rcParams["text.usetex"] = True
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 6.5
    fig, ax = plt.subplots(figsize=(88 / 25.4, 50 / 25.4), dpi=1200)
    fig.subplots_adjust(left=0.16, right=0.85, bottom=0.18, top=0.98)

    # 遍历图形的四个边框，并分别设置它们的线宽
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

    lines = []
    for ii in range(len(robot_list_all)):
        robot_list = robot_list_all[ii]
        # robot_list2 = robot_list_all2[ii]
        # robot_list = [x for x in robot_list if abs(x) <= 5.5e3]
        # robot_list_average = average_every_n(robot_list, 50, keep_len=True)
        robot_list_average = robot_list
        # robot_list_average = robot_list - robot_list2
        episodes_robot_list = np.arange(0, len(robot_list))

        if label_list is not None:
            line_ii, = ax.plot(episodes_robot_list, robot_list_average, linewidth=0.5,
                               color=list(my_color_map[ii]) + [alpha], label=label_list[ii])
        else:
            line_ii, = ax.plot(episodes_robot_list, robot_list_average, linewidth=0.5,
                               color=list(my_color_map[ii]) + [alpha])
        lines.append(line_ii)

    plt.legend(lines, [lines[ii].get_label() for ii in range(len(lines))],loc="lower right", frameon=False)

    if fix_axis:
        ax.set_xlim(0, 4000)
        ax.set_xticks([0, 1000, 2000, 3000, 4000])
        # ax.set_ylim(-5000, 1000)
        # ax.set_yticks([-5000, -4000, -3000, -2000, -1000, 0, 1000])
        ax.set_ylim(-1500, 500)
        ax.set_yticks([-1500, -1000, -500, 0, 500])
    ax.set_xlabel(r"Episodes")
    ax.set_ylabel(r"have data epi")

    if save_file is not None and if_save:
        # 文件名
        log_time = datetime.now()
        formatted_log_time = log_time.strftime("%Y-%m-%d %H-%M-%S")
        fig_file_name = save_file + f"have_data_num" + "【" + formatted_log_time + "】.png"
        plt.savefig(fig_file_name, transparent=True, dpi=1200)

    if show_mode == "show":
        plt.show()

    return fig

if __name__ == "__main__":
    load_file_list1 = [
        "../result/stat/320/",
        # "../result/stat/312/",
    ]
    label_list1 = [
        "0.01 and 20",
        # 0.2,
    ]

    if_save1 = True
    # if_save1 = False

    show_mode1 = "no_show"
    # show_mode1 = "show"

    plot_have_data_num(load_file_list1, if_save1, show_mode1, label_list1, fix_axis=False)