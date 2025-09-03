import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from developsuit.utils.plot_utils import average_every_n, std_every_n
from datetime import datetime


def D_mean(D_list):
    D_list_mean = np.full_like(D_list, np.nan)
    for i in range(len(D_list)):
        start = max(0, i - 100)  # 确定起始索引，不能小于 0
        end = min(len(D_list), i + 101)  # 确定结束索引，不能大于 a 的长度
        valid_values = D_list[start:end]  # 选择有效的值
        valid_values = valid_values[~np.isnan(valid_values)]  # 去除 np.nan 值
        if len(valid_values) > 0:  # 如果有有效的值，计算平均值
            D_list_mean[i] = np.mean(valid_values)
    return D_list_mean

def plot_D_paper(load_file_gmm, load_file_nogmm, if_save, show_mode, fix_axis=False):
    save_file = f"../fig/D/"

    try:
        df1 = pd.read_csv('{}/D.csv'.format(load_file_gmm), header=None)
        Dgmm_list = df1.values.reshape(-1)
    except:
        Dgmm_list = []
    try:
        df2 = pd.read_csv('{}/env_is_gmm.csv'.format(load_file_gmm), header=None)
        isgmm_list = df2.values.reshape(-1)
    except:
        isgmm_list = []

    Dgmm_list = np.array(Dgmm_list)
    isgmm_list = np.array(isgmm_list)
    isgmm_list[0:5000] = True
    Dgmm_list = np.where(isgmm_list, Dgmm_list, np.nan)

    try:
        df3 = pd.read_csv('{}/D.csv'.format(load_file_nogmm), header=None)
        Dnogmm_list = df3.values.reshape(-1)
    except:
        Dnogmm_list = []

    Dnogmm_list = np.array(Dnogmm_list)

    # 图片设置
    plt.rcParams["text.usetex"] = True
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 6.5
    fig, ax = plt.subplots(figsize=(80 / 25.4, 50 / 25.4), dpi=1200)
    fig.subplots_adjust(left=0.15, right=0.95, bottom=0.18, top=0.98)

    # 遍历图形的四个边框，并分别设置它们的线宽
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

    Dgmm_list_mean = 1. - D_mean(Dgmm_list)
    Dnogmm_list_mean = 1. - D_mean(Dnogmm_list)

    episodes_gmm_list = list(range(Dgmm_list_mean.shape[0]))
    episodes_nogmm_list = list(range(Dnogmm_list_mean.shape[0]))

    line1, = ax.plot(episodes_gmm_list, Dgmm_list_mean, linewidth=0.5, color=(0, 0.5, 0.8), label="with AEG")
    line2, = ax.plot(episodes_nogmm_list, Dnogmm_list_mean, linewidth=0.5, color=(0.13, 0.54, 0.13), label="with UEG")

    plt.legend([line1, line2], [line1.get_label(), line2.get_label()], loc="upper left", frameon=False)

    if fix_axis:
        ax.set_xlim(0, 500000)
        ax.set_xticks([0, 100000, 200000, 300000, 400000, 500000])
        ax.set_ylim(0.1, 0.9)
        # ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel(r"Episodes")
    ax.set_ylabel(r"Difficulty of environment")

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
    # load_file_gmm1 = f"../result/gmm/644/"
    # load_file_nogmm1 = f"../result/gmm/644-nogmm/"

    load_file_gmm1 = f"../result/dyn/110/"
    load_file_nogmm1 = None

    if_save1 = True
    # if_save1 = False

    show_mode1 = "no_show"
    # show_mode1 = "show"

    fix_axis1 = False
    # fix_axis1 = True

    plot_D_paper(load_file_gmm1, load_file_nogmm1, if_save1, show_mode1, fix_axis=fix_axis1)