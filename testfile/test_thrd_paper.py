import os
from collections import deque
from datetime import datetime, timedelta
from multiprocessing import Lock, Value, Process
import time
from developsuit.DRL_utils.HFCA import *
from developsuit.envs.env1 import Env as TestEnv
from developsuit.utils.plot_utils import *
from developsuit.utils.log_train import *

load_file_test = "../result/14/1436-thrd-flex/"
log_file_all = "../log/paper_test/"
show_mode = "no_show"

success_ratio_test = False
success_ratio_test = True

threading = 20
test_episodes = 50
episode_length_g = 1800
n_global_get_act_g = 50

# 测试选项
deterministic_test = False
deterministic_test = True
done_stop = True
done_sleep = True
cnt_done = False
noise_std = None
# noise_std = 0.04

if success_ratio_test:
    cnt_done = True
    done_sleep = False

####################################################################################################
time_save = deque(maxlen=10)
lock = Lock()


def env_test(episodes, all_episode0, all_success0, dis_min_g0, dis_min_g_n0, dis_min_r0, dis_min_r_n0,
             robot_cnt0, object_cnt0, k, seed0):
    np.random.seed(seed0)
    num_agents = 3

    actor_lr = 1e-4
    critic_lr = 3e-4
    opti_eps = 1e-5
    weight_decay = 0
    clip_param = 0.2
    num_mini_batch = 1
    value_loss_coef = 1
    entropy_coef = 0.0001
    max_grad_norm = 10
    fc_depth_3_g = True
    fc_depth_3_l = True
    use_orthogonal_init = True
    device = torch.device("cuda")

    ppo_epoch_l = 100
    ppo_epoch_g = 60
    data_chunk_length = 100

    env = TestEnv(n_robots=num_agents, show_mode=show_mode)

    obs_dim = env.obs_dim_robot
    act_dim = env.action_dim_robot
    critic_obs_dim = env.obs_critic_dim_robot_V
    max_act = env.action_max

    obs_dim_g = env.obs_dim_global
    act_dim_g = env.action_dim_global
    critic_obs_dim_g = env.obs_critic_dim_global_V
    max_act_g = env.action_max_global
    min_act_g = env.action_min_global

    policy = Policy_l(num_agents, obs_dim, critic_obs_dim, act_dim, max_act, fc_depth_3_l, actor_lr, critic_lr,
                      opti_eps,
                      weight_decay, clip_param, ppo_epoch_l, num_mini_batch, data_chunk_length, value_loss_coef,
                      entropy_coef, max_grad_norm, use_orthogonal_init, device)

    policy_g = Policy_g(obs_dim_g, critic_obs_dim_g, act_dim_g, max_act_g, min_act_g, fc_depth_3_g, actor_lr, critic_lr,
                        opti_eps, weight_decay, clip_param, ppo_epoch_g, num_mini_batch, data_chunk_length,
                        value_loss_coef,
                        entropy_coef, max_grad_norm, use_orthogonal_init, device)

    policy.load_net(load_file_test)
    policy.prep_rollout()
    policy_g.load_net(load_file_test)
    policy_g.prep_rollout()

    for episode in range(episodes):
        t_start = time.time()
        time_save.append(t_start)
        env.reset()
        flag_local_arrive = False
        contact = False
        contact_g = False
        out_flex = False
        step = 0
        flag_global_arrive_stay = False
        success_epi = "not arrived =_=!"
        for _ in range(episode_length_g):
            env.get_rdm_pos(noise_std)
            dis_min_r_epi = np.min(np.linalg.norm(env.robots_pos[:, np.newaxis, :] - env.obstacle_pos, axis=2)
                                   - env.robots_size_myenv.reshape([-1, 1]) - env.obstacle_size[:, 0].reshape([1, -1]))
            logic_nopass = np.logical_not(env.obstacle_arena.obs_pass)
            dis_min_g_epi = np.min((np.linalg.norm(env.board_qpos[0:2] - env.obstacle_pos[logic_nopass], axis=1)
                                    - env.obstacle_size[logic_nopass, 0] - env.board_catch_size))
            with lock:
                dis_min_r0.value = (dis_min_r0.value * dis_min_r_n0.value + dis_min_r_epi) / (dis_min_r_n0.value + 1)
                dis_min_r_n0.value += 1
                dis_min_g0.value = (dis_min_g0.value * dis_min_g_n0.value + dis_min_g_epi) / (dis_min_g_n0.value + 1)
                dis_min_g_n0.value += 1

            flag_global_arrive = env.is_global_arrive()
            if flag_global_arrive:
                flag_global_arrive_stay = True
            if (step % n_global_get_act_g == 0 or flag_local_arrive.all()) and not flag_global_arrive_stay:
                flag_new_target = True
                step = 0
            else:
                flag_new_target = False
            step += 1

            if flag_new_target:
                # 取global观测
                obs_g = env.get_obs_global(noise_std=noise_std)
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
                env.new_target_r(target, heading, noise_std)

            if flag_global_arrive:
                target = env.target_board
                heading = np.array([0])
                env.new_target_r(target, heading, noise_std)

            # 取robot观测
            obs = env.get_obs_multi_robots(noise_std)
            obs = np.expand_dims(obs, axis=0)

            # 计算robot动作
            with torch.no_grad():
                policy.prep_rollout()
                actions, _, _ = policy.get_actions(obs, deterministic=deterministic_test)
                actions = actions.detach().cpu().numpy()
            # step
            reward, done, terminated, reward_global, flag_local_arrive \
                = env.step(actions, target, heading, update_dis_g=flag_new_target, test=True)
            if env.cnt_id.size != 0:
                contact = True
            R_flex = env.get_reward_flexspece(-1, if_robots=True)[0]
            if R_flex == -1:
                out_flex = True
            _, R_cnt = env.get_reward_g_obs(1, 0.1, 1, -1)
            if R_cnt == -1:
                contact_g = True
            if cnt_done and done_stop and (contact or contact_g):
                if contact:
                    success_epi = "Robot cnt =_=!"
                    with lock:
                        robot_cnt0.value += 1
                else:
                    success_epi = "Object cnt =_=!"
                    with lock:
                        object_cnt0.value += 1
                if done_sleep:
                    time.sleep(0.1)
                break
            if flag_global_arrive or (done and all(flag_local_arrive)):
                # if terminated and not (contact or contact_g or out_flex):
                if not (contact or contact_g):
                    success_epi = "success ^_^"
                    with lock:
                        all_success0.value += 1
                if done_stop:
                    if done_sleep:
                        time.sleep(0.1)
                    break
        with lock:
            all_episode0.value += 1

        if k == 0:
            log_epi(episodes, episode, t_start, success_epi, all_success0.value, all_episode0.value, dis_min_r0.value,
                    dis_min_g0.value)


def log_epi(episodes, episode, t_start, success_epi, success, all_episode0, dis_min_r0, dis_min_g0):
    t_end = time.time()
    t_epi = t_end - t_start
    t_nepi = t_end - time_save[0]
    t_left = t_nepi * (episodes - 1 - episode) / len(time_save)
    t_h = t_left // 3600
    t_m = (t_left - 3600 * t_h) // 60
    t_s = (t_left - 3600 * t_h - 60 * t_m) // 1
    predict_end_time = datetime.now() + timedelta(seconds=t_left)
    formatted_predict_end_time = predict_end_time.strftime("%Y年%m月%d日 %H时%M分%S秒")
    formatted_now_time = datetime.now().strftime("%Y年%m月%d日 %H时%M分%S秒")
    if episode % 1 == 0:
        print("当前回合数：{:d}，此回合{}，总成功率：{:.2f}%，, dis_min_r平均{:.4f}, dis_min_g平均{:.4f},"
              "单步时间：{:.3f}s，预计剩余时间：{:.0f}h:{:.0f}m:{:.0f}s,"
              " 预计完成时间: {}, 当前时间: {}"
              .format(all_episode0, success_epi, 100 * success / all_episode0,
                      dis_min_r0, dis_min_g0,
                      t_epi, t_h, t_m, t_s,
                      formatted_predict_end_time, formatted_now_time))


def log_test(log_file0, file_name, info0, env0):
    text = ""

    # 加入训练日志
    text += info0

    # 环境函数
    text += "环境\n\n"
    # func = getattr(type(env0), "__init__", None)
    func_code = inspect.getsource(TestEnv.__init__)
    text += func_code
    text += "\n#########################################################################\n\n"

    # 日志文件名
    log_time = datetime.now()
    formatted_log_time = log_time.strftime("%Y-%m-%d %H-%M-%S")
    demo_file_name = os.path.basename(file_name)[:-3]
    log_file_name = demo_file_name + "【" + formatted_log_time + "】"

    log_file_dic_path = log_file0 + "/"
    if not os.path.exists(log_file_dic_path):
        os.mkdir(log_file_dic_path)

    log_file_path = log_file_dic_path + log_file_name + ".txt"

    # 写入
    with open(log_file_path, 'w') as file:
        file.write(text)


if __name__ == "__main__":
    start_time = datetime.now()
    start_time_sec = time.time()
    all_episode = Value("i", 0)
    all_success = Value("i", 0)
    dis_min_g = Value("d", 0)
    dis_min_g_n = Value("i", 0)
    dis_min_r = Value("d", 0)
    dis_min_r_n = Value("i", 0)
    robot_cnt = Value("i", 0)
    object_cnt = Value("i", 0)
    threads = []
    for kk in range(threading):
        seed = np.random.randint(0, 2 ** 31 - 1)
        thread = Process(target=env_test,
                         args=(test_episodes, all_episode, all_success, dis_min_g, dis_min_g_n, dis_min_r, dis_min_r_n,
                               robot_cnt, object_cnt, kk, seed))
        threads.append(thread)

        thread.start()

    for kk in range(threading):
        threads[kk].join()
        threads[kk].close()

    end_time = datetime.now()
    end_time_sec = time.time()
    t_all = end_time_sec - start_time_sec
    hours = t_all // 3600
    minutes = (t_all - 3600 * hours) // 60
    seconds = (t_all - 3600 * hours - 60 * minutes) // 1

    formatted_start_time = start_time.strftime("%Y-%m-%d %H:%M:%S")
    formatted_end_time = end_time.strftime("%Y-%m-%d %H:%M:%S")

    info = ""
    info += "训练开始时间为：{}".format(formatted_start_time) + "\n"
    info += "训练结束时间为：{}".format(formatted_end_time) + "\n"
    info += "共测试{:d}个循环，总成功率为{:.2f}%，机器人碰撞率{:2f}%，物体碰撞率{:2f}%，总训练时间为：{:.0f}h:{:.0f}m:{:.0f}s，平均单循环时间：{:.3f}s\n".format(
        all_episode.value, 100 * all_success.value / all_episode.value,
                           100 * robot_cnt.value / all_episode.value, 100 * object_cnt.value / all_episode.value,
        hours, minutes, seconds, t_all / all_episode.value
    )

    print(info)
    log_test(log_file_all, __file__, info, env_test)

###########################################################
