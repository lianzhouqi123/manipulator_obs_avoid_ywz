from collections import deque
from datetime import timedelta
from multiprocessing import Lock, Value, Process
import time
from developsuit.DRL_utils.PPO.Policy import *
from developsuit.DRL_utils.NN.nn2 import *
from developsuit.envs.env_gmm_2_3 import Env as TestEnv
from developsuit.DRL_utils.GMM.gmm import GMM_model
from developsuit.utils.utils import *
from developsuit.utils.log_train import *

load_file_test = "../result/gmm/644/"
# load_file_test = "../result/7d/316/"
log_file_all = "../log/test_thrd_gmm/"
show_mode = "no_show"
# show_mode = "show"

success_ratio_test = False
success_ratio_test = True

threading = 2
test_episodes = 500
episode_length = 500
x_num = 8
y_num = 16
z_num = 1
# goal_norm1 = np.array([0., 0., 0.])
# goal_norm1 = np.array([0., 0.8, 0.])
goal_norm1 = np.array([0.8, 0., 0.])
# goal_norm1 = np.array([0.8, 0.8, 0.])

# 测试选项
deterministic_test = False
deterministic_test = True
done_stop = True
done_sleep = True
cnt_done = True

env_reset_state = "random"
# env_reset_state = "gmm"
# env_reset_state = "difficult_stage"

if success_ratio_test:
    cnt_done = True
    done_sleep = False

####################################################################################################
time_save = deque(maxlen=10)
lock = Lock()


def env_test(episodes, all_episode0, all_success0, k, seed0, x_ii0, y_ii0, z_ii0, x_num0, y_num0, z_num0, goal_norm):
    np.random.seed(seed0)
    actor_lr = 1e-4
    critic_lr = 3e-4
    device = torch.device("cuda")
    ppo_epoch = 80
    data_chunk_length = 80

    env = TestEnv(show_mode=show_mode)

    new_x0 = (env.rdm_pos_range[0, 1] - env.rdm_pos_range[0, 0]) / x_num0 * x_ii0 + env.rdm_pos_range[0, 0]
    new_x1 = (env.rdm_pos_range[0, 1] - env.rdm_pos_range[0, 0]) / x_num0 * (x_ii0 + 1) + env.rdm_pos_range[0, 0]
    new_y0 = (env.rdm_pos_range[1, 1] - env.rdm_pos_range[1, 0]) / y_num0 * y_ii0 + env.rdm_pos_range[1, 0]
    new_y1 = (env.rdm_pos_range[1, 1] - env.rdm_pos_range[1, 0]) / y_num0 * (y_ii0 + 1) + env.rdm_pos_range[1, 0]
    new_z0 = (env.rdm_pos_range[2, 1] - env.rdm_pos_range[2, 0]) / z_num0 * z_ii0 + env.rdm_pos_range[2, 0]
    new_z1 = (env.rdm_pos_range[2, 1] - env.rdm_pos_range[2, 0]) / z_num0 * (z_ii0 + 1) + env.rdm_pos_range[2, 0]
    env.obstacle_arena.set_property(rdm_pos_range=np.array([[new_x0, new_x1], [new_y0, new_y1], [new_z0, new_z1]]))

    obs_dim = env.obs_dim_robot
    act_dim = env.action_dim_robot
    critic_obs_dim = env.obs_critic_dim
    max_act = env.action_max

    actor = Actor(obs_dim, act_dim, max_act, device)
    critic = Critic(critic_obs_dim, device)
    policy = PPO(actor, critic, actor_lr, critic_lr, ppo_epoch, data_chunk_length, device)
    policy.load_net(load_file_test)
    policy.prep_rollout()


    gmm_model = GMM_model()
    if env_reset_state == "gmm":
        gmm_model.load_model(load_file=load_file_test)
    env.reset()

    for episode in range(episodes):
        t_start = time.time()
        time_save.append(t_start)
        env.reset()
        env.target_end = env.goal_from_norm(goal_norm)
        step = 0
        for _ in range(episode_length):
            # 取robot观测
            obs = env.get_obs()
            obs = np.expand_dims(np.expand_dims(obs, axis=0), axis=0)

            # 计算robot动作
            with torch.no_grad():
                policy.prep_rollout()
                actions, _, _ = policy.get_actions(obs, deterministic=deterministic_test)
                actions = actions.detach().cpu().numpy()
            # step
            reward, done, terminate, contact = env.step(actions, test=True)
            if step == episode_length - 1:
                done = True
            step += 1
            if cnt_done and done_stop and contact:
                success_epi = "Cnt =_=!"
                if done_sleep:
                    time.sleep(0.1)
                break
            if done:
                if contact:
                    success_epi = "Cnt =_=!"
                else:
                    if terminate:
                        success_epi = "Success ^_^"
                        with lock:
                            all_success0.value += 1
                    else:
                        success_epi = "Not arrived =_=!"

                if done_stop:
                    if done_sleep:
                        time.sleep(0.1)
                    break
        with lock:
            all_episode0.value += 1

        if k == 0:
            log_epi(episodes, episode, t_start, success_epi, all_success0.value, all_episode0.value)


def log_epi(episodes, episode, t_start, success_epi, success, all_episode0):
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
        print("当前回合数：{:d}，此回合{}，总成功率：{:.2f}%, "
              "单步时间：{:.3f}s，预计剩余时间：{:.0f}h:{:.0f}m:{:.0f}s,"
              " 预计完成时间: {}, 当前时间: {}"
              .format(all_episode0, success_epi, 100 * success / all_episode0,
                      t_epi, t_h, t_m, t_s,
                      formatted_predict_end_time, formatted_now_time))


def log_test(log_file0, file_name, info0, env0):
    text = ""

    # 加入训练日志
    text += info0

    text += "\n"
    text += "load_file_test: " + load_file_test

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
    success_ratio_list = np.ones([x_num, y_num, z_num])
    for z_ii in range(z_num):
        for y_ii in range(y_num):
            # if y_ii >= 13 or y_ii <= -1:
            #     continue
            for x_ii in range(x_num):
                # if x_ii >= 70:
                #     continue
                print("x:{:d}/{:d},y:{:d}/{:d},z:{:d}/{:d}:".format(x_ii, x_num, y_ii, y_num, z_ii, z_num))
                all_episode = Value("i", 0)
                all_success = Value("i", 0)
                threads = []
                for kk in range(threading):
                    seed = np.random.randint(0, 2 ** 31 - 1)
                    thread = Process(target=env_test,
                                     args=(test_episodes, all_episode, all_success, kk, seed, x_ii, y_ii, z_ii,
                                           x_num, y_num, z_num, goal_norm1))
                    threads.append(thread)

                    thread.start()

                for kk in range(threading):
                    threads[kk].join()
                    threads[kk].close()

                success_ratio_list[x_ii, y_ii, z_ii] = all_success.value / all_episode.value

    end_time = datetime.now()
    end_time_sec = time.time()
    t_all = end_time_sec - start_time_sec
    hours = t_all // 3600
    minutes = (t_all - 3600 * hours) // 60
    seconds = (t_all - 3600 * hours - 60 * minutes) // 1

    formatted_start_time = start_time.strftime("%Y-%m-%d %H:%M:%S")
    formatted_end_time = end_time.strftime("%Y-%m-%d %H:%M:%S")

    info = ""
    info += "测试开始时间为：{}".format(formatted_start_time) + "\n"
    info += "测试结束时间为：{}".format(formatted_end_time) + "\n"
    info += "共测试{:d}个循环，总测试时间为：{:.0f}h:{:.0f}m:{:.0f}s，平均单循环时间：{:.3f}s\n".format(
        all_episode.value,
        hours, minutes, seconds, t_all / all_episode.value
    )
    enva = TestEnv(show_mode=show_mode)
    info += "归一化目标位置：{}，目标位置：{}".format(goal_norm1, enva.goal_from_norm(goal_norm1)) + "\n"

    for z_ii in range(z_num):
        for y_ii in range(y_num):
            for x_ii in range(x_num):
                if success_ratio_list[x_ii, y_ii, z_ii] == 1.:
                    continue
                new_x0a = (enva.rdm_pos_range[0, 1] - enva.rdm_pos_range[0, 0]) / x_num * x_ii + enva.rdm_pos_range[0, 0]
                new_x1a = (enva.rdm_pos_range[0, 1] - enva.rdm_pos_range[0, 0]) / x_num * (x_ii + 1) + enva.rdm_pos_range[
                    0, 0]
                new_y0a = (enva.rdm_pos_range[1, 1] - enva.rdm_pos_range[1, 0]) / y_num * y_ii + enva.rdm_pos_range[1, 0]
                new_y1a = (enva.rdm_pos_range[1, 1] - enva.rdm_pos_range[1, 0]) / y_num * (y_ii + 1) + enva.rdm_pos_range[
                    1, 0]
                new_z0a = (enva.rdm_pos_range[2, 1] - enva.rdm_pos_range[2, 0]) / z_num * z_ii + enva.rdm_pos_range[2, 0]
                new_z1a = (enva.rdm_pos_range[2, 1] - enva.rdm_pos_range[2, 0]) / z_num * (z_ii + 1) + enva.rdm_pos_range[
                    2, 0]
                info += ("x={:d}，y={:d}，z={:d}, [{:.2f}, {:.2f}], [{:.2f}, {:.2f}], [{:.2f}, {:.2f}]: "
                         "总成功率为{:.2f}%\n").format(
                    x_ii, y_ii, z_ii, new_x0a, new_x1a, new_y0a, new_y1a, new_z0a, new_z1a,
                    100 * success_ratio_list[x_ii, y_ii, z_ii],
                )
    info += "env_reset_state: {}".format(env_reset_state) + "\n"

    print(info)
    log_test(log_file_all, __file__, info, env_test)

###########################################################
