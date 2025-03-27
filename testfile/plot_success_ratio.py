import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from developsuit.utils.plot_utils import average_every_n, std_every_n
from datetime import datetime


def plot_success_ratio(array, xy_space, x_no100_id, y_no100_id, rate_no100, if_save, show_mode, fix_axis=False):
    save_file = f"../fig/succ_ratio/"

    # 图片设置
    plt.rcParams["text.usetex"] = True
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 6.5
    fig, ax = plt.subplots(figsize=(80 / 25.4, 50 / 25.4), dpi=1200)
    fig.subplots_adjust(left=0.15, right=0.95, bottom=0.18, top=0.98)

    # 遍历图形的四个边框，并分别设置它们的线宽
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

    array = array.transpose()
    x_num = array.shape[1]
    y_num = array.shape[0]
    x_point = np.linspace(xy_space[0, 0], xy_space[0, 1], x_num + 1)
    y_point = np.linspace(xy_space[1, 0], xy_space[1, 1], y_num + 1)

    # 调颜色
    x_point = np.hstack((x_point, np.array([0.7])))
    array = np.hstack((array, np.ones([y_point.shape[0] - 1, 1]) * 0.9))

    plt.pcolormesh(x_point, y_point, array, cmap='viridis', shading="flat", alpha=0.8)

    plt.colorbar(label='Success Rate')

    x_no100 = x_point[0] + (x_no100_id + 0.5) * (x_point[1] - x_point[0])
    y_no100 = y_point[0] + (y_no100_id + 0.5) * (y_point[1] - y_point[0])
    for jj in range(x_no100.shape[0]):
        plt.text(x_no100[jj], y_no100[jj], f"{rate_no100[jj] * 100:.1f}\%",
                 ha='center', va='center', color='red', fontsize=4.5)

    if fix_axis:
        ax.set_xlim(0.25, 0.65)
        ax.set_xticks([0.25, 0.35, 0.45, 0.55, 0.65])
        ax.set_ylim(-0.4, 0.4)
        # ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel(r"$\it{x}$" + " (m) ")
    ax.set_ylabel(r"$\it{y}$" + " (m) ")
    # ax2.set_ylabel(r"Global Agent Reward")

    if save_file is not None and if_save:
        # 文件名
        log_time = datetime.now()
        formatted_log_time = log_time.strftime("%Y-%m-%d %H-%M-%S")
        fig_file_name = save_file + f"D" + "【" + formatted_log_time + "】.png"
        plt.savefig(fig_file_name, transparent=True, dpi=1200)

    if show_mode == "show":
        plt.show()

    return fig

if __name__ == "__main__":
    x_num1 = 8
    y_num1 = 16
    array1 = np.ones([x_num1, y_num1], dtype=np.float32)
    x_no100_id1 = np.array([2, 3, 0, 1, 2, 3])
    y_no100_id1 = np.array([6, 6, 7, 7, 7, 7])
    rate_no100a = np.array([0.997, 0.995, 0.953, 0.992, 0.954, 0.977])
    for ii in range(x_no100_id1.shape[0]):
        array1[x_no100_id1[ii], y_no100_id1[ii]] = rate_no100a[ii]

    xy_space1 = np.array([[0.25, 0.65], [-0.4, 0.4]])

    isgmm_only1 = True
    # isgmm_only1 = False

    if_save1 = True
    # if_save1 = False

    show_mode1 = "no_show"
    # show_mode1 = "show"

    fix_axis1 = True
    # fix_axis1 = False

    plot_success_ratio(array1, xy_space1, x_no100_id1, y_no100_id1, rate_no100a, if_save1, show_mode1, fix_axis1)