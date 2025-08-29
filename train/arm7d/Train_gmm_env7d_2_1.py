import csv
import time
from developsuit.DRL_utils.PPO.Policy import *
from developsuit.DRL_utils.NN.nn1 import *
from developsuit.DRL_utils.Buffer.buffer1 import Buffer
from developsuit.DRL_utils.GMM.gmm import GMM_model
from developsuit.DRL_utils.Buffer.buffer_gmm2 import Buffer_gmm2
from developsuit.DRL_utils.runner.runner_thrd_gmm.runner_gmm_env2_1 import Runner_gmm_env2_1 as Runner_use
from developsuit.DRL_utils.runner.runner_thrd_gmm.runner_gmm_env2_1 import run
from developsuit.envs.env_gmm_2_1 import Env
from developsuit.utils.log_train import *
from developsuit.utils.utils import *
from testfile.plot_reward_arm import plot_reward_arm

# 下一个试随机目标，自动拟合障碍物
# 注意修改runner中的env
run_mode = "train"
run_mode = "test"
# run_mode = "plot_track"

load_file_test = "../../result/gmm/606/"

load_file_train = "../../result/gmm/602/"
load_file_train = None

save_file = "../../result/gmm/604/"
save_file_trackfig = "../fig/aaa/"

show_mode = "show"
# show_mode = "no_show"

success_ratio_test = False
# success_ratio_test = True

# 测试选项
deterministic_test = False
deterministic_test = True
done_stop = True
done_sleep = True
cnt_done = False
if_filter = True

env_reset_state = "random"
env_reset_state = "gmm"
env_reset_state = "difficult_stage"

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
reward_stop_n = 1e5
gamma = 0.98
gae_lambda = 0.98
device = torch.device("cuda")

gmm_buffer_epi_size = 50
buffer_save_1epi_max = 80
good_sample_low_rate_start = 0.4
good_sample_low_rate_end = 0.0
good_sample_high_rate_start = 0.9
good_sample_high_rate_end = 0.6
pre_train_epoch = 50
explore_rate = 0.4
change_n_components = 100000
n_fit_gmm = 10
n_components_range = range(50, 51)

ppo_epoch = 80
data_chunk_length = 80
threading = 10
episodes = 12000
episode_length = 800

env = Env(show_mode=show_mode)

param_train = {"threading": threading, "episodes": episodes, "episode_length": episode_length,
               "actor_lr": actor_lr, "critic_lr": critic_lr, "min_lr": min_lr, "data_chunk_length": data_chunk_length,
               "gamma": gamma, "gae_lambda": gae_lambda, "ppo_epoch": ppo_epoch,
               "gmm_buffer_epi_size": gmm_buffer_epi_size, "n_fit_gmm": n_fit_gmm, "explore_rate": explore_rate,
               "change_n_components": change_n_components, "n_components_range": n_components_range,
               "good_sample_low_rate_start": good_sample_low_rate_start,
               "good_sample_low_rate_end": good_sample_low_rate_end,
               "good_sample_high_rate_start": good_sample_high_rate_start,
               "good_sample_high_rate_end": good_sample_high_rate_end,
               "pre_train_epoch": pre_train_epoch, "buffer_save_1epi_max": buffer_save_1epi_max,
               }

ohter_func = [run]

obs_dim = env.obs_dim_robot
act_dim = env.action_dim_robot
critic_obs_dim = env.obs_critic_dim
max_act = env.action_max

env_create_info_size = env.env_create_info_size

actor = Actor(obs_dim, act_dim, max_act, device)
critic = Critic(critic_obs_dim, device)
policy = PPO(actor, critic, actor_lr, critic_lr, ppo_epoch, data_chunk_length, device)

if run_mode == "train":
    policy_create = (obs_dim, act_dim, max_act, critic_obs_dim,
                     actor_lr, critic_lr, ppo_epoch, data_chunk_length)
    buffer = Buffer()

    gmm_model = GMM_model()
    buffer_gmm = Buffer_gmm2(gmm_buffer_epi_size, env_create_info_size, buffer_save_1epi_max)

    runner = Runner_use(buffer, buffer_gmm, policy, gmm_model, threading, reward_stop_n, gamma, gae_lambda, min_lr,
                        device, change_n_components, n_components_range, n_fit_gmm, explore_rate,
                        good_sample_low_rate_start, good_sample_low_rate_end,
                        good_sample_high_rate_start, good_sample_high_rate_end,
                        episodes, episode_length, policy_create, pre_train_epoch)

    text_func = log_func(env, runner, ohter_func)

    if load_file_train is not None:
        policy.load_net(load_file_train)
        # train_dmodel.load_net(load_file_train)

    if not os.path.exists(save_file):
        os.mkdir(save_file)

    (reward_list, value_loss_list, policy_loss_list, train_info) = runner.run()

    ###########################################################
    # 存模型
    policy.save_net(save_file)
    gmm_model.save_model(save_file)
    with open('{}/reward.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(reward_list)
    ##########################################################
    # 画图
    fig_all = []
    fig_name_all = []

    fig = plot_reward_arm(save_file, if_save=False, show_mode="no_show")
    fig_name = "rewards"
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
    policy.load_net(load_file_test)
    policy.prep_rollout()
    gmm_model = GMM_model()
    gmm_model.load_model(load_file=load_file_test)
    env.reset()
    xpos_start = env.arm_xpos.copy()

    reward_pl = [0] * episodes  # 记录每回合奖励总和
    dis_min_r_all = [0] * episodes
    success = 0
    for episode in range(episodes):
        if env_reset_state == "gmm":
            env_create_info = gmm_model.sample(1).reshape([-1])
            env.reset(env_create_info)
        elif env_reset_state == "difficult_stage":
            goal_pos_norm = np.random.rand(3) * 2 - 1
            goal_pos = env.goal_from_norm(goal_pos_norm)
            cylinder_bottom_point = ((goal_pos - xpos_start) * 0.2 + xpos_start).reshape([-1])
            cylinder_top_point = ((goal_pos - xpos_start) * 0.8 + xpos_start).reshape([-1])
            r = 0.15
            obs_pos = random_point_in_cylinder(cylinder_bottom_point, cylinder_top_point, r, num_points=1).reshape([-1])
            obs_size = ((np.random.rand(1) * 2 - 1) * (env.rdm_size_range[0, 1] - env.rdm_size_range[0, 0]) + (
                    env.rdm_size_range[0, 0] + env.rdm_size_range[0, 1])).reshape([-1]) / 2
            obsinfo_norm = env.obsinfo_norm(np.hstack((obs_pos, obs_size))).reshape([-1])
            obsinfo_norm = np.clip(obsinfo_norm, -1., 1.)
            env_create_info = np.hstack((goal_pos_norm, obsinfo_norm)).reshape([-1])
            env.reset(env_create_info)
        else:
            env.reset()
        reward_total = 0
        contact = False
        good_env = False
        for step in range(episode_length):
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
            reward_total += reward.mean()
            if step == episode_length - 1:
                done = True
            if cnt_done and done_stop and contact:
                print("Cnt =_=!")
                if done_sleep:
                    time.sleep(0.1)
                break
            if done:
                # if good_sample_low_rate < env.difficult_state_count / (
                #         env.easy_state_count + env.difficult_state_count) < good_sample_high_rate:
                #     good_env = True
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

        reward_pl[episode] = reward_total
        print("Episode {}，成功率：{:.2f}%，奖励：{}, cnt_robot: {}, good_env: {}".format(
            episode, success / (episode + 1) * 100, reward_total, contact, good_env))
    print("成功率为：{:.2f}%".format(success / episodes * 100))

elif run_mode == "plot_track":
    env = Env(show_mode=show_mode)
    policy.load_net(load_file_test)
    policy.prep_rollout()

    # run_save_track(env, policy, policy_g, episode_length_g, n_global_get_act_g, deterministic_test,
    #                cnt_done, done_stop, done_sleep, if_filter=if_filter, save_file=save_file_trackfig)
