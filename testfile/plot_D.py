import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from developsuit.utils.plot_utils import average_every_n, std_every_n
from datetime import datetime


def plot_D(load_file, isgmm_only, if_save, show_mode, fix_axis=False):
    save_file = f"../fig/D/"

    try:
        df = pd.read_csv('{}/D.csv'.format(load_file), header=None)
        D_list = df.values.reshape(-1)
    except:
        D_list = []
    try:
        df = pd.read_csv('{}/env_is_gmm.csv'.format(load_file), header=None)
        isgmm_list = df.values.reshape(-1)
    except:
        isgmm_list = []

    D_list = np.array(D_list)
    isgmm_list = np.array(isgmm_list)
    if isgmm_only:
        D_list = np.where(isgmm_list, D_list, np.nan)

    # 图片设置
    plt.rcParams["text.usetex"] = True
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 6.5
    fig, ax = plt.subplots(figsize=(80 / 25.4, 50 / 25.4), dpi=1200)
    fig.subplots_adjust(left=0.15, right=0.95, bottom=0.18, top=0.98)

    # 遍历图形的四个边框，并分别设置它们的线宽
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

    D_list_mean = np.full_like(D_list, np.nan)
    for i in range(len(D_list)):
        start = max(0, i - 40)  # 确定起始索引，不能小于 0
        end = min(len(D_list), i + 41)  # 确定结束索引，不能大于 a 的长度
        valid_values = D_list[start:end]  # 选择有效的值
        valid_values = valid_values[~np.isnan(valid_values)]  # 去除 np.nan 值
        if len(valid_values) > 0:  # 如果有有效的值，计算平均值
            D_list_mean[i] = np.mean(valid_values)

    episodes_list = list(range(D_list_mean.shape[0]))

    # ax.plot(episodes_robot_list, robot_list, linewidth=0.5, color=(0, 0.5, 0.8, 0.4))
    line1, = ax.plot(episodes_list, D_list_mean, linewidth=0.5, color=(0, 0.5, 0.8), label="with AEG")

    if fix_axis:
        ax.set_xlim(0, 500000)
        ax.set_xticks([0, 100000, 200000, 300000, 400000, 500000])
        ax.set_ylim(0.1, 0.9)
        # ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel(r"Episodes")
    ax.set_ylabel(r"D")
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
    load_file_gmm1 = f"../result/gmm/643/"
    # load_file_nogmm1 = f"../result/7d/316/"

    isgmm_only1 = True
    # isgmm_only1 = False

    if_save1 = True
    # if_save1 = False

    show_mode1 = "no_show"
    # show_mode1 = "show"

    plot_D(load_file_gmm1, isgmm_only1, if_save1, show_mode1, fix_axis=True)