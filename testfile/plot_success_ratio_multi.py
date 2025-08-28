import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from developsuit.utils.plot_utils import average_every_n, std_every_n
from datetime import datetime


def plot_success_ratio(array, xy_space, goal_space, x_no100_id, y_no100_id, rate_no100, goal_pos,
                       if_save, show_mode, fix_axis=False):
    save_file = f"../fig/succ_ratio/"

    rows = array.shape[0]
    cols = array.shape[1]
    x_num = array.shape[2]
    y_num = array.shape[3]

    # 图片设置
    plt.rcParams["text.usetex"] = True
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 8
    fig = plt.figure(figsize=(170 / 25.4, 180 / 25.4), dpi=1200)
    # fig.subplots_adjust(left=0.1, right=0.95, bottom=0.05, top=0.98)
    axs = [[None, None], [None, None], [None, None], [None, None], ]
    axs_xstart = np.array([0.15, 0.6])
    axs_ystart = np.array([0.08, 0.32, 0.56, 0.8])
    axs_xlength = np.array([0.39, 0.39])
    axs_ylength = np.array([0.19, 0.19, 0.19, 0.19])

    # 调颜色
    cmap = "viridis"
    vmax = 1.
    vmin = 0.7
    x_point = np.linspace(xy_space[0, 0], xy_space[0, 1], x_num + 1)
    y_point = np.linspace(xy_space[1, 0], xy_space[1, 1], y_num + 1)
    for i_row in range(rows):
        for i_col in range(cols):
            # if i_row == 1 and i_col == 1:
            #     vmin = 0.2
            # else:
            #     vmin = 0.8

            axs[i_row][i_col] = fig.add_axes([axs_xstart[i_col], axs_ystart[i_row],
                                              axs_xlength[i_col], axs_ylength[i_row]])
            # 遍历图形的四个边框，并分别设置它们的线宽
            for spine in axs[i_row][i_col].spines.values():
                spine.set_linewidth(1.0)
            # 画成功率
            array_ij = array[i_row, i_col, :, :]
            array_ij = array_ij.transpose()

            c1 = axs[i_row][i_col].pcolormesh(x_point, y_point, array_ij, cmap=cmap, shading="flat",
                                              vmin=vmin, vmax=vmax, alpha=0.8)
            cbar = plt.colorbar(c1, ax=axs[i_row][i_col])
            cbar.set_label("Success rate")
            axs[i_row][i_col].scatter(goal_pos[i_row][0], goal_pos[i_row][1], marker="D", s=3, color="blue",
                                      edgecolor="blue", linewidth=1)

            # 画目标空间
            goal_space_line = patches.Rectangle((goal_space[0, 0], goal_space[1, 0]),
                                                goal_space[0, 1] - goal_space[0, 0], goal_space[1, 1] - goal_space[1, 0],
                                                linewidth=0.3, edgecolor='blue', facecolor='none')
            axs[i_row][i_col].add_patch(goal_space_line)

            # 标成功率
            x_no100_id_ij = x_no100_id[i_row][i_col]
            y_no100_id_ij = y_no100_id[i_row][i_col]
            rate_no100_ij = rate_no100[i_row][i_col]
            x_no100 = x_point[0] + (x_no100_id_ij + 0.5) * (x_point[1] - x_point[0])
            y_no100 = y_point[0] + (y_no100_id_ij + 0.5) * (y_point[1] - y_point[0])
            for jj in range(x_no100.shape[0]):
                axs[i_row][i_col].text(x_no100[jj], y_no100[jj], f"{rate_no100_ij[jj] * 100:.1f}\%",
                                       ha='center', va='center', color='red', fontsize=4.5)

            if fix_axis:
                axs[i_row][i_col].set_xlim(0.25, 0.65)
                axs[i_row][i_col].set_xticks([0.25, 0.35, 0.45, 0.55, 0.65])
                axs[i_row][i_col].set_ylim(-0.4, 0.4)
                # ax.set_yticks([0, 0.25, 0.5, 0.75, 1])

            if i_row == 0:
                axs[i_row][i_col].set_xlabel(r"$\it{x}$" + " (m) ")
            if i_col == 0:
                axs[i_row][i_col].set_ylabel(r"$\it{y}$" + " (m) ")

    # 为每列添加标题
    textcol_pos_col = np.ones([cols + 1]) * 0.015
    textcol_pos_row = np.array([0.06, axs_xstart[0] + axs_xlength[0] / 2, axs_xstart[1] + axs_xlength[1] / 2])
    fig.text(textcol_pos_row[0], textcol_pos_col[0], f"Goal position",
             ha="center", va="center", color="black")
    fig.text(textcol_pos_row[1], textcol_pos_col[1], f"Agent trained with AEG",
             ha="center", va="center", color="black")
    fig.text(textcol_pos_row[2], textcol_pos_col[2], f"Agent trained with UEG",
             ha="center", va="center", color="black")

    # 为每行添加标题
    textrow_pos_col = np.array([axs_ystart[i] + axs_ylength[i] / 2 for i in range(rows)])
    textrow_pos_row = np.ones([rows]) * textcol_pos_row[0]
    for i in range(rows):
        fig.text(textrow_pos_row[i], textrow_pos_col[i], goal_pos[i],
                 ha="center", va="center", color="black", rotation="vertical")

    if save_file is not None and if_save:
        # 文件名
        log_time = datetime.now()
        formatted_log_time = log_time.strftime("%Y-%m-%d %H-%M-%S")
        fig_file_name = save_file + f"success_rate" + "【" + formatted_log_time + "】.png"
        plt.savefig(fig_file_name, transparent=True, dpi=1200)

    if show_mode == "show":
        plt.show()

    return fig


if __name__ == "__main__":
    x_num1 = 8
    y_num1 = 16
    rows1 = 4
    cols1 = 2
    array1 = np.ones([rows1, cols1, x_num1, y_num1], dtype=np.float32)
    x_no100_id1 = [
        [np.array([]), np.array([0, 2, 3, 4, 0, 1, 2, 3, 4]), ],
        [np.array([3, 4, 4]), np.array([0, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4]), ],
        [np.array([1, 1, 2, 3]), np.array([0, 1, 2, 3, 4, 5, 6, 5, 6]), ],
        [np.array([2, 3, 4, 5, 6, 3, 4, 5]),
         np.array([0, 1, 0, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6, 7, 5, 6, 7]), ],
    ]
    y_no100_id1 = [
        [np.array([]), np.array([7, 7, 7, 7, 8, 8, 8, 8, 8]), ],
        [np.array([5, 5, 6]), np.array([10, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12]), ],
        [np.array([8, 9, 9, 9]), np.array([7, 7, 7, 7, 7, 7, 7, 8, 8]), ],
        [np.array([8, 8, 8, 8, 8, 9, 9, 9]),
         np.array([9, 9, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 12, 12, 12]), ],
    ]
    rate_no100a = [
        [np.array([]), np.array([0.978, 0.998, 0.933, 0.99, 0.998, 0.985, 0.921, 0.949, 0.913]), ],
        [np.array([0.996, 0.995, 0.99]),
         np.array([0.859, 0.205, 0.648, 0.916, 0.98, 0.992, 0.855, 0.884, 0.873, 0.897, 0.951]), ],
        [np.array([0.998, 0.995, 0.983, 0.998]),
         np.array([0.985, 0.963, 0.984, 0.979, 0.86, 0.87, 0.966, 0.998, 0.998]), ],
        [np.array([0.949, 0.831, 0.845, 0.965, 0.998, 0.999, 0.981, 0.987]),
         np.array(
             [0.941, 0.999, 0.857, 0.948, 0.939, 0.887, 0.846, 0.905, 0.982, 0.999, 0.975, 0.771, 0.818, 0.984, 0.959,
              0.916, 0.997]), ],
    ]

    goal_pos1 = [(0.425, 0, 0.15), (0.425, 0.24, 0.15), (0.525, 0, 0.15), (0.525, 0.24, 0.15)]
    for i_row1 in range(rows1):
        for i_col1 in range(cols1):
            for ii in range(x_no100_id1[i_row1][i_col1].shape[0]):
                array1[i_row1, i_col1, x_no100_id1[i_row1][i_col1][ii], y_no100_id1[i_row1][i_col1][ii]] \
                    = rate_no100a[i_row1][i_col1][ii]

    xy_space1 = np.array([[0.25, 0.65], [-0.4, 0.4]])
    goal_space1 = np.array([[0.35, 0.55], [-0.3, 0.3]])

    isgmm_only1 = True
    # isgmm_only1 = False

    if_save1 = True
    # if_save1 = False

    show_mode1 = "no_show"
    # show_mode1 = "show"

    fix_axis1 = True
    # fix_axis1 = False

    plot_success_ratio(array1, xy_space1, goal_space1, x_no100_id1, y_no100_id1, rate_no100a, goal_pos1,
                       if_save1, show_mode1, fix_axis1)
