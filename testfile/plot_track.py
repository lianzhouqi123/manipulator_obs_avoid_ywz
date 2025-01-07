from datetime import datetime

import numpy as np
import torch
import time
import math as m
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from developsuit.utils.plot_utils import average_every_n


def create_star_points(radius, center, num_points=5, inner_ratio=None):
    if inner_ratio is None:
        inner_ratio = 2 * m.sin(4 * m.pi / num_points) * m.sin(m.pi / num_points) / (1 - m.cos(4 * m.pi / num_points))
        # inner_ratio2 = m.sqrt((m.sin(4 * m.pi / num_points) * (m.cos(7d * m.pi / num_points) - 6d) / (
        #             m.cos(4 * m.pi / num_points) - 6d)) ** 7d + (m.cos(7d * m.pi / num_points)) ** 7d)
    angles_in = np.linspace(0, 2 * m.pi, num_points, endpoint=False) - m.pi / 2
    angles_out = angles_in + m.pi / num_points

    outer_points = np.array([(np.cos(angle), np.sin(angle)) for angle in angles_out]) * radius
    inner_points = np.array([(np.cos(angle), np.sin(angle)) for angle in angles_in]) * radius * inner_ratio

    points = []
    for ii in range(num_points):
        points.append(inner_points[ii])
        points.append(outer_points[ii])

    return points + center


def circle_hid_edge(xy, r, n_point=80):
    points = xy + np.array(
        [[r * m.cos(2 * ii * m.pi / n_point), r * m.sin(2 * ii * m.pi / n_point)] for ii in range(n_point)])
    plt.plot(points[:, 0], points[:, 1], color=(0, 0, 0), linewidth=1, linestyle='--')


def myarrow(ax, start_point, end_point, l=0.1, theta=25 / 180 * m.pi):
    theta_track = m.atan2((start_point - end_point)[1], (start_point - end_point)[0])
    point_l = end_point + l * np.array([m.cos(theta_track + theta), m.sin(theta_track + theta)])
    point_r = end_point + l * np.array([m.cos(theta_track - theta), m.sin(theta_track - theta)])
    ax.plot([end_point[0], point_l[0]], [end_point[1], point_l[1]], linewidth=1, color=(0, 0, 0), linestyle='-')
    ax.plot([end_point[0], point_r[0]], [end_point[1], point_r[1]], linewidth=1, color=(0, 0, 0), linestyle='-')


def run_save_track(env, policy, policy_g, episode_length, n_get_act, deterministic_test,
                   cnt_done, done_stop, done_sleep, if_filter=False, save_file=None):
    env.reset()
    track_save = []
    board_track_save = []
    reward_total = 0
    reward_global_total = 0
    flag_local_arrive = False
    contact = False
    success = False
    step = 0
    flag_global_arrive_stay = False
    for _ in range(episode_length):
        track_save.append(env.robots_pos_myenv)
        board_track_save.append(env.board_qpos[0:2])
        flag_global_arrive = env.is_global_arrive()
        if flag_global_arrive:
            flag_global_arrive_stay = True
        if (step % n_get_act == 0 or flag_local_arrive.all()) and not flag_global_arrive_stay:
            flag_new_target = True
            step = 0
        else:
            flag_new_target = False
        step += 1

        if flag_new_target:
            # 取global观测
            obs_g = env.get_obs_global()
            obs_g = np.expand_dims(np.expand_dims(obs_g, axis=0), axis=0)

            # 计算global动作
            with (torch.no_grad()):
                policy_g.prep_rollout()
                actions_g, _, _ = policy_g.get_actions(obs_g, deterministic=deterministic_test)
            actions_g = actions_g.detach().cpu().numpy().reshape([-1])
            target_ref = actions_g[0:2]
            heading_ref = actions_g[2:3]
            target = env.get_target(target_ref)
            heading = env.get_heading(heading_ref)
            env.new_target_r(target, heading)

        if flag_global_arrive:
            target = env.target_board
            heading = np.array([0])
            env.new_target_r(target, heading)

        # 取robot观测
        obs = env.get_obs_multi_robots()
        obs = np.expand_dims(obs, axis=0)

        # 计算robot动作
        with torch.no_grad():
            policy.prep_rollout()
            actions, _, _ = policy.get_actions(obs, deterministic=deterministic_test)
            actions = actions.detach().cpu().numpy()
        # step
        reward, done, terminated, reward_global, flag_local_arrive \
            = env.step(actions, target, heading, update_dis_g=flag_new_target, test=True)
        reward_total += reward.mean()
        reward_global_total += reward_global

        if env.cnt_id.size != 0:
            contact = True
        if cnt_done and done_stop and contact:
            print("Fail =_=!")
            if done_sleep:
                time.sleep(1)
            break
        if done and all(flag_local_arrive):
            if terminated and not contact:
                print("success ^_^")
                success += 1
            else:
                print("Fail =_=!")
            if done_stop:
                if done_sleep:
                    time.sleep(1)
                break

    plot_track(env, track_save, board_track_save, if_filter, save_file)
    # plot_track(env, track_save, board_track_save)

    return reward_total, reward_global_total, success


def plot_track(env, track, board_track, if_filter=False, save_file=None):
    n_step = len(track)
    n_agents = track[0].shape[0]

    track_agent = [np.vstack([track[jj][ii] for jj in range(n_step)]) for ii in range(n_agents)]
    board_track = np.array(board_track)
    size_ground = env.arena.size_ground

    if if_filter:
        filter_num = 40
        for ii in range(n_agents):
            track_agent_x = np.vstack(average_every_n(track_agent[ii][:, 0], filter_num, keep_len=True))
            track_agent_y = np.vstack(average_every_n(track_agent[ii][:, 1], filter_num, keep_len=True))
            track_agent[ii] = np.hstack((track_agent_x, track_agent_y))
        board_track_x = np.vstack(average_every_n(board_track[:, 0], filter_num, keep_len=True))
        board_track_y = np.vstack(average_every_n(board_track[:, 1], filter_num, keep_len=True))
        board_track = np.hstack((board_track_x, board_track_y))

    # 图片设置
    plt.rcParams["text.usetex"] = True
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 8
    fig, ax = plt.subplots(figsize=(85 / 25.4, 95 / 25.4), dpi=1200)
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.1, top=0.98)
    ax.set_xlim(-size_ground[0], size_ground[0])
    ax.set_ylim(-1, size_ground[1])
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\it{x}$" + " (m) ")
    ax.set_ylabel(r"$\it{y}$" + " (m) ")

    # 遍历图形的四个边框，并分别设置它们的线宽
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    # 画障碍物
    # 图例标志
    obs_p = False
    obs_n = False
    for jj in range(len(env.obstacle_pos)):
        if env.obstacle_arena.obs_pass[jj]:
            cir_color = (0.6, 0.65, 0.7)
        else:
            cir_color = (0.2, 0.25, 0.3)
        # 为第一次创建的加图例
        if not obs_p and env.obstacle_arena.obs_pass[jj]:
            circle = Circle(xy=env.obstacle_pos[jj], radius=env.obstacle_size[jj, 0],
                            edgecolor=cir_color, facecolor=cir_color, label="Surmountable obstacle")
            obs_p = True
        elif not obs_n and not env.obstacle_arena.obs_pass[jj]:
            circle = Circle(xy=env.obstacle_pos[jj], radius=env.obstacle_size[jj, 0],
                            edgecolor=cir_color, facecolor=cir_color, label="Unsurmountable obstacle")
            obs_n = True
        else:
            circle = Circle(xy=env.obstacle_pos[jj], radius=env.obstacle_size[jj, 0],
                            edgecolor=cir_color, facecolor=cir_color)
        ax.add_patch(circle)

    # 画起点
    for ii in range(n_agents):
        car_init_ii = np.array([env.l_form * m.cos(2 * m.pi / n_agents * ii + m.pi / 2),
                                env.l_form * m.sin(2 * m.pi / n_agents * ii + m.pi / 2)])
        circle = Circle(xy=car_init_ii, radius=env.robots[ii].arm.size[0],
                        edgecolor=(0, 0.6, 0.6), facecolor=(0, 0.6, 0.6))  # 你可以改变facecolor来选择颜色
        ax.add_patch(circle)

    circle = Circle(xy=(0.0, 0.0), radius=env.board_catch_size,
                    edgecolor=(0.13, 0.54, 0.13), facecolor=(0.13, 0.54, 0.13, 1))  # 你可以改变facecolor来选择颜色
    ax.add_patch(circle)

    # 画终点
    for ii in range(n_agents):
        target = env.target_board
        x = env.l_form * m.cos(2 * m.pi / n_agents * ii + m.pi / 2)
        y = env.l_form * m.sin(2 * m.pi / n_agents * ii + m.pi / 2)
        target_ii = target + np.array([x, y])

        star_points = create_star_points(env.robots[ii].arm.size[0], target_ii)
        star = Polygon(star_points, closed=True, edgecolor=(1, 0, 0), facecolor=(1, 0, 0, 0.3))
        ax.add_patch(star)

    star_points = create_star_points(env.board_catch_size, env.target_board)
    star = Polygon(star_points, closed=True, edgecolor=(1, 0, 0), facecolor=(1, 0, 0, 0.3), label="Target")
    ax.add_patch(star)

    # 画轨迹
    ax.plot(track_agent[0][:, 0], track_agent[0][:, 1], linewidth=1.0, color=(0, 0.6, 0.6), linestyle='-',
            label="Robots")
    for ii in range(1, n_agents):
        ax.plot(track_agent[ii][:, 0], track_agent[ii][:, 1], linewidth=1.0, color=(0, 0.6, 0.6), linestyle='-')

    # 画轨迹(34, 139, 34)
    ax.plot(board_track[:, 0], board_track[:, 1], linewidth=1.0, color=(0.13, 0.54, 0.13), linestyle='-',
            label="Transported object")

    # 画中间点
    for jj in np.linspace(0, n_step - 1, 4 + 2)[1:-1]:
        jj = int(jj)
        board_jj = board_track[jj, :]
        for ii in range(n_agents):
            robot_ii = track_agent[ii][jj, :]
            circle = Circle(xy=robot_ii, radius=env.robots[ii].arm.size[0],
                            edgecolor=(0, 0.6, 0.6), facecolor=(0, 0.6, 0.6, 0.5))
            circle.set_zorder(10)
            ax.add_patch(circle)
            # circle_hid_edge(xy=robot_ii, r=env.robots[ii].robot.size[0])
            plt.plot([board_jj[0], robot_ii[0]], [board_jj[1], robot_ii[1]],
                     color=(0, 0, 0), linewidth=0.5, linestyle='--')

        circle = Circle(xy=board_jj, radius=0.1,
                        edgecolor=(0.13, 0.54, 0.13), facecolor=(0.13, 0.54, 0.13, 0.5))
        circle.set_zorder(10)
        ax.add_patch(circle)


    # # 画箭头
    # # 定义箭头的起点和终点
    # for jj in np.linspace(0, n_step - 6d, 5 + 7d)[6d:-6d]:
    #     jj = int(jj)
    #     start_point = board_track[jj, :]  # 起点坐标 (x, y)
    #     end_point = board_track[jj + 5, :]  # 终点坐标 (x, y)
    #
    #     # 绘制箭头
    #     myarrow(ax, start_point, end_point)
    #
    # # 画箭头
    # # 定义箭头的起点和终点
    # for jj in np.linspace(0, n_step - 6d, 5 + 7d)[6d:-6d]:
    #     jj = int(jj)
    #     for ii in range(n_agents):
    #         start_point = track_agent[ii][jj, :]  # 起点坐标 (x, y)
    #         end_point = track_agent[ii][jj + 5, :]  # 终点坐标 (x, y)
    #
    #         # 绘制箭头
    #         myarrow(ax, start_point, end_point)

    plt.legend(loc="upper left", frameon=False, handleheight=0.8)
    if save_file is not None:
        # 文件名
        log_time = datetime.now()
        formatted_log_time = log_time.strftime("%Y-%m-%d %H-%M-%S")
        fig_file_name = save_file + f"track" + "【" + formatted_log_time + "】.png"
        plt.savefig(fig_file_name, transparent=True, dpi=1200)
    # plt.show()
