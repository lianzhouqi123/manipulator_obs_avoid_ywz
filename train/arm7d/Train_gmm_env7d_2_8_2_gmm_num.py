import csv
import time
from developsuit.DRL_utils.PPO.Policy import *
from developsuit.DRL_utils.NN.nn2 import *
from developsuit.DRL_utils.Buffer.buffer1 import Buffer
from developsuit.DRL_utils.GMM.gmm import GMM_model
from developsuit.DRL_utils.Buffer.buffer_gmm4 import Buffer_gmm4
from developsuit.DRL_utils.Buffer.buffer_reward_long import Buffer_reward_long
from developsuit.DRL_utils.runner.runner_thrd_gmm.runner_gmm_env2_8_eval_save_gmm_num import Runner_gmm_env2_8_eval_save_gmm_num as Runner_use
from developsuit.DRL_utils.runner.runner_thrd_gmm.runner_gmm_env2_8_eval_save_gmm_num import run
from developsuit.envs.arm7d.env_gmm_2_3 import Env
from developsuit.utils.log_train import *
from developsuit.utils.utils import *
from testfile.plot_reward_arm import plot_reward_arm
from testfile.plot_value_loss import plot_value_loss
from testfile.plot_D import plot_D
from testfile.plot_eval_return import plot_eval_return
from testfile.plot_eval_success_rate import plot_eval_success_rate
from testfile.plot_gmm_data_num import plot_gmm_data_num
from testfile.plot_gmm_data_num_epi import plot_gmm_data_num_epi
from testfile.plot_have_data_num import plot_have_data_num
from developsuit.DRL_utils.utils.MeadStd import *

# 不同pre_train
# 注意修改runner中的env
run_mode = "train"
# run_mode = "test"

load_file_test = "../../result/stat/322/"
epi_load = None
# epi_load = 20000

load_file_train = "../../result/stat/301/"
load_file_train = None

save_file = "../../result/stat/322/"
save_file_trackfig = "../fig/aaa/"

show_mode = "show"
show_mode = "no_show"

success_ratio_test = False
# success_ratio_test = True

# 测试选项
deterministic_test = False
deterministic_test = True
done_stop = True
done_sleep = True
cnt_done = True
cal_DR = True

env_reset_state = "random"
# env_reset_state = "edge"
env_reset_state = "gmm"
# env_reset_state = "difficult_stage"

if success_ratio_test:
    done_stop = True
    done_sleep = True
    cnt_done = True
    show_mode = "no_show"

log_file_all = "../../log/gmm/"
###########################################################
actor_lr = 1e-4
critic_lr = 3e-4
min_lr = 0
reward_stop_n = 1e7
gamma = 0.98
gae_lambda = 0.95
device = torch.device("cuda")

buffer_save_1epi_max = 20
good_sample_low_rate_start = 0.7
good_sample_low_rate_end = -0.3
good_sample_high_rate_start = 1.0
good_sample_high_rate_end = 0.0
pre_train_epoch = 5000
explore_rate = 0.4
explore_rate_pre = 0.7
goal_save_radius = 1e-2
half_timestep = 400  # 回合数半衰期
decay_rate_time = 0.5  # 半衰期时剩的量
half_DR = 0.3  # 难度值半衰点
decay_halftime_DR = 5  # 半衰点半衰时长
change_n_components = 200000
n_fit_gmm = 20
n_components_range = range(30, 31)
reward_long_max_epi = 500
save_epi_list = [10000, 20000, 30000, 40000]
# save_epi_list = []
# save_epi_list = []

ppo_epoch = 140
mini_batch_size = 40
threading = 10
episodes = 50000
episode_length = 500
eval_epi = 100
eval_times = 100

env = Env(show_mode=show_mode)

param_train = {"threading": threading, "episodes": episodes, "episode_length": episode_length,
               "actor_lr": actor_lr, "critic_lr": critic_lr, "min_lr": min_lr, "mini_batch_size": mini_batch_size,
               "gamma": gamma, "gae_lambda": gae_lambda, "ppo_epoch": ppo_epoch,
               "n_fit_gmm": n_fit_gmm, "explore_rate": explore_rate, "explore_rate_pre": explore_rate_pre,
               "change_n_components": change_n_components, "n_components_range": n_components_range,
               "good_sample_low_rate_start": good_sample_low_rate_start,
               "good_sample_low_rate_end": good_sample_low_rate_end,
               "good_sample_high_rate_start": good_sample_high_rate_start,
               "good_sample_high_rate_end": good_sample_high_rate_end,
               "half_DR": half_DR,
               "half_timestep": half_timestep, "decay_rate_time": decay_rate_time,
               "decay_halftime_DR": decay_halftime_DR,
               "pre_train_epoch": pre_train_epoch, "buffer_save_1epi_max": buffer_save_1epi_max,
               "goal_save_radius": goal_save_radius, "save_epi_list": save_epi_list,
               }

other_func = [run]

obs_dim = env.obs_dim_robot
act_dim = env.action_dim_robot
critic_obs_dim = env.obs_critic_dim
max_act = env.action_max

env_create_info_size = env.env_create_info_size

actor = Actor(obs_dim, act_dim, max_act, device)
critic = Critic(critic_obs_dim, device)
policy = PPO(actor, critic, actor_lr, critic_lr, ppo_epoch, mini_batch_size, device)

if run_mode == "train":
    policy_create = (obs_dim, act_dim, max_act, critic_obs_dim,
                     actor_lr, critic_lr, ppo_epoch, mini_batch_size)
    buffer = Buffer()

    gmm_model = GMM_model()
    buffer_gmm = Buffer_gmm4(env_create_info_size, half_DR, half_timestep, decay_halftime_DR, decay_rate_time,
                             buffer_save_1epi_max)
    buffer_reward_long = Buffer_reward_long(reward_long_max_epi)

    runner = Runner_use(buffer, buffer_gmm, buffer_reward_long, policy, gmm_model, threading, reward_stop_n,
                        gamma, gae_lambda, min_lr,
                        device, change_n_components, n_components_range, n_fit_gmm, explore_rate, explore_rate_pre,
                        good_sample_low_rate_start, good_sample_low_rate_end,
                        good_sample_high_rate_start, good_sample_high_rate_end,
                        episodes, episode_length, policy_create, pre_train_epoch, goal_save_radius,
                        eval_epi, eval_times, save_epi_list, save_file)

    text_func = log_func(env, runner, other_func)

    if load_file_train is not None:
        policy.load_net(load_file_train)
        gmm_model.load_model(load_file=load_file_test)

    if not os.path.exists(save_file):
        os.mkdir(save_file)

    (reward_list, value_loss_list, policy_loss_list, D_curr_list, env_is_gmm_list,
     eval_terminate_all, eval_return_all, have_data_num_list, buffer_gmm_num_epi_list,
     buffer_gmm_num_list, train_info) = runner.run()

    eval_return_all = np.array(eval_return_all)
    eval_return_all = [np.mean(eval_return_all[eval_times * ii: eval_times * (ii + 1)])
                       for ii in range(eval_return_all.size // eval_times)]
    eval_terminate_all = np.array(eval_terminate_all)
    eval_terminate_all = [np.mean(eval_terminate_all[eval_times * ii: eval_times * (ii + 1)])
                       for ii in range(eval_terminate_all.size // eval_times)]

    ###########################################################
    # 存模型

    policy.save_net(save_file)
    gmm_model.save_model(save_file)
    with open('{}/reward.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(reward_list)
    with open('{}/value_loss.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(value_loss_list)
    with open('{}/D.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(D_curr_list)
    with open('{}/env_is_gmm.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(env_is_gmm_list)
    with open('{}/eval_terminate.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(eval_terminate_all)
    with open('{}/eval_return.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(eval_return_all)
    with open('{}/have_data_num.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(have_data_num_list)
    with open('{}/buffer_gmm_num_epi.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(buffer_gmm_num_epi_list)
    with open('{}/buffer_gmm_num.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(buffer_gmm_num_list)
    ##########################################################
    # 画图
    fig_all = []
    fig_name_all = []

    fig = plot_reward_arm(save_file, if_save=False, show_mode="no_show")
    fig_name = "rewards"
    fig_all.append(fig)
    fig_name_all.append(fig_name)
    fig = plot_value_loss(save_file, if_save=False, show_mode="no_show")
    fig_name = "value_loss"
    fig_all.append(fig)
    fig_name_all.append(fig_name)
    fig = plot_D(save_file, isgmm_only=True, if_save=False, show_mode="no_show")
    fig_name = "D"
    fig_all.append(fig)
    fig_name_all.append(fig_name)
    fig = plot_eval_return(save_file, if_save=False, show_mode="no_show", eval_epi=eval_epi)
    fig_name = "eval_return"
    fig_all.append(fig)
    fig_name_all.append(fig_name)
    fig = plot_eval_success_rate(save_file, if_save=False, show_mode="no_show", eval_epi=eval_epi)
    fig_name = "eval_success_rate"
    fig_all.append(fig)
    fig_name_all.append(fig_name)
    fig = plot_gmm_data_num([save_file], if_save=False, show_mode="no_show")
    fig_name = "buffer_gmm_num"
    fig_all.append(fig)
    fig_name_all.append(fig_name)
    fig = plot_gmm_data_num_epi([save_file], if_save=False, show_mode="no_show")
    fig_name = "buffer_gmm_num_epi"
    fig_all.append(fig)
    fig_name_all.append(fig_name)
    fig = plot_have_data_num([save_file], if_save=False, show_mode="no_show")
    fig_name = "have_data_num"
    fig_all.append(fig)
    fig_name_all.append(fig_name)
    ##########################################################
    # 生成日志

    demo_file_path = __file__
    train_env_file_path = inspect.getfile(Env)
    network_file_path = inspect.getfile(Actor)
    policy_file_path = inspect.getfile(PPO)
    gmm_file_path = inspect.getfile(GMM_model)
    Buffer_file_path = inspect.getfile(Buffer)
    runner_file_path = inspect.getfile(Runner_use)
    save_file_path = save_file
    load_file_path = load_file_train

    file_info = {"demo_file_path": demo_file_path, "train_env_file_path": train_env_file_path,
                 "network_file_path": network_file_path, "policy_file_path": policy_file_path,
                 "gmm_file_path": gmm_file_path,
                 "Buffer_file_path": Buffer_file_path, "runner_file_path": runner_file_path,
                 "save_file_path": save_file_path, "load_file_path": load_file_path, }

    log_train(file_info, train_info, param_train, text_func,
              log_file_all, fig_all, fig_name_all)

#########################################################################################
elif run_mode == "test":
    if epi_load is not None:
        policy.load_net(load_file_test, name="_" + str(epi_load))
    else:
        policy.load_net(load_file_test)
    policy.prep_rollout()
    gmm_model = GMM_model()
    gmm_model.load_model(load_file=load_file_test)
    env.reset()
    xpos_start = env.arm_xpos.copy()

    reward_pl = [0] * episodes  # 记录每回合奖励总和
    dis_min_r_all = [0] * episodes
    success = 0
    diificult_rate = None
    for episode in range(episodes):
        if cal_DR:
            values_all = []
            rewards_all = []
            dones_all = []
            reward_scal = RewardScaling([1], gamma, reward_stop_n)
            reward_scal.set(n=reward_stop_n, mean=-0.3347, S = 0.9593)

        if env_reset_state == "gmm":
            env_create_info = gmm_model.sample(1).reshape([-1])
            env.reset(env_create_info)
        elif env_reset_state == "difficult_stage":
            goal_pos_norm = np.random.rand(3) * 2 - 1
            goal_pos = env.goal_from_norm(goal_pos_norm)
            cylinder_bottom_point = ((goal_pos - xpos_start) * 0.2 + xpos_start).reshape([-1])
            cylinder_top_point = ((goal_pos - xpos_start) * 0.8 + xpos_start).reshape([-1])
            r = 0.1
            obs_pos = random_point_in_cylinder(cylinder_bottom_point, cylinder_top_point, r, num_points=1).reshape([-1])
            obsinfo_norm = env.obsinfo_norm(obs_pos).reshape([-1])
            obsinfo_norm = np.clip(obsinfo_norm, -1., 1.)
            env_create_info = np.hstack((goal_pos_norm, obsinfo_norm)).reshape([-1])
            env.reset(env_create_info)
        elif env_reset_state == "edge":
            env.reset("edge")
        else:
            env.reset()
        reward_total = 0
        contact = False
        for step in range(episode_length):
            # 取robot观测
            obs = env.get_obs()
            obs = np.expand_dims(np.expand_dims(obs, axis=0), axis=0)

            # 计算robot动作
            with torch.no_grad():
                actions, _, _ = policy.get_actions(obs, deterministic=deterministic_test)
                actions = actions.detach().cpu().numpy()

            # step
            reward, done, terminate, contact = env.step(actions, test=True)
            if cal_DR:
                reward = reward.reshape([1])
                reward = reward_scal(reward)
                rewards_all.append(reward.reshape([]))
                dones_all.append(done)
            reward_total += reward.mean()
            if step == episode_length - 1:
                done = True
            if cnt_done and done_stop and contact:
                print("Cnt =_=!")
                if done_sleep:
                    time.sleep(0.1)
                break
            if done:
                if contact:
                    print("Cnt =_=!")
                else:
                    if terminate:
                        print("Success ^_^")
                        success += 1
                    else:
                        print("Not arrived =_=!")

                if done_stop:
                    if done_sleep:
                        time.sleep(0.1)
                    break

        if cal_DR:
            obs_critic = np.expand_dims(np.expand_dims(env.get_obs(), axis=0), axis=0)
            with torch.no_grad():
                values = policy.get_values(obs_critic).detach().cpu().numpy().reshape([])
                values_all.append(values)
            values_all = np.array(values_all)
            rewards_all = np.array(rewards_all)
            dones_all = np.array(dones_all).reshape([-1])

            # 计算 长期reward 值
            reward_long_all = np.zeros(rewards_all.shape[0])
            reward_long = 0.
            for step in reversed(range(rewards_all.shape[0])):
                if dones_all[step]:
                    reward_long = 0.
                reward_long = gamma * reward_long + rewards_all[step].reshape([])
                reward_long_all[step] = reward_long.reshape([])

            # 计算gmm label
            good_point = 0
            bad_point = 0
            for jj in range(reward_long_all.shape[0]):
                if reward_long_all[jj] > 0 or dones_all[jj]:
                    good_point += 1
                else:
                    bad_point += 1
            diificult_rate = good_point / (good_point + bad_point)

        reward_pl[episode] = reward_total
        print("Episode {}，成功率：{:.2f}%，奖励：{}, cnt_robot: {}, DR: {}".format(
            episode, success / (episode + 1) * 100, reward_total, contact, diificult_rate))
    print("成功率为：{:.2f}%".format(success / episodes * 100))
