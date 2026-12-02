import csv
import time
from developsuit.DRL_utils.PPO.Policy import *
from developsuit.DRL_utils.NN.nn2 import *
from developsuit.DRL_utils.paired.ACagent import ACAgent as ACAgent_env
from developsuit.DRL_utils.Buffer.buffer1 import Buffer
from developsuit.DRL_utils.Buffer.buffer_no_clear import Buffer as Buffer_env
from developsuit.DRL_utils.runner.paired.runner_paired_gmm_dyn_env1_2eval import Runner_paired_dyn_env1_2eval as Runner_use
from developsuit.DRL_utils.runner.paired.runner_paired_gmm_dyn_env1_2eval import run
from developsuit.envs.dynamic.env_gmm_dyn_1_2 import Env
from developsuit.utils.log_train import *
from developsuit.utils.utils import *
from testfile.plot_reward_arm import plot_reward_arm
from testfile.plot_regret import plot_regret
from testfile.plot_value_loss import plot_value_loss
from testfile.plot_eval_return import plot_eval_return
from testfile.plot_eval_success_rate import plot_eval_success_rate
from developsuit.DRL_utils.utils.MeadStd import *

run_mode = "train"
# run_mode = "test"

load_file_test = "../../result/paired/106/"

load_file_train = "../../result/paired/101/"
load_file_train = None

save_file = "../../result/paired/106/"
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
# env_reset_state = "difficult_stage"

if success_ratio_test:
    done_stop = True
    done_sleep = True
    cnt_done = True
    show_mode = "no_show"

log_file_all = "../../log/paired/"
###########################################################
actor_lr = 2e-4
critic_lr = 6e-4
min_lr = 0
reward_stop_n = 1e7
gamma = 0.98
gae_lambda = 0.95
device = torch.device("cuda")

start_train_data_num = 100
buffer_env_size = 100
ppo_epoch_env = 10
mini_batch_size_env = 16
env_train_epi = 10

save_epi_list = []
# save_epi_list = [5010, 10000, 15000, 20000, 25000, 30000, 35000, 40000, 45000]

ppo_epoch = 20
mini_batch_size = 256
threading = 10
episodes = 30000
episode_length = 400
eval_epi = 100
eval_times = 100

env = Env(show_mode=show_mode)

param_train = {"threading": threading, "episodes": episodes, "episode_length": episode_length,
               "actor_lr": actor_lr, "critic_lr": critic_lr, "min_lr": min_lr, "mini_batch_size": mini_batch_size,
               "gamma": gamma, "gae_lambda": gae_lambda, "ppo_epoch": ppo_epoch,"save_epi_list": save_epi_list,
               "start_train_data_num": start_train_data_num, "env_train_epi": env_train_epi,
               }

other_func = [run]

obs_dim = env.obs_dim_robot
act_dim = env.action_dim_robot
critic_obs_dim = env.obs_critic_dim
max_act = env.action_max
actor_env_obs_dim = 16
actor_env_act_dim = env.env_create_info_size
actor_env_max_act = 1
critic_env_obs_dim = 16

env_create_info_size = env.env_create_info_size

actor = Actor(obs_dim, act_dim, max_act, device)
critic = Critic(critic_obs_dim, device)
policy = PPO(actor, critic, actor_lr, critic_lr, ppo_epoch, mini_batch_size, device)

actor_adv = Actor(obs_dim, act_dim, max_act, device)
critic_adv = Critic(critic_obs_dim, device)
policy_adv = PPO(actor_adv, critic_adv, actor_lr, critic_lr, ppo_epoch, mini_batch_size, device)

agent_env = ACAgent_env(actor_env_obs_dim, actor_env_act_dim, actor_env_max_act, critic_env_obs_dim, device)
policy_env = PPO(agent_env.actor, agent_env.critic, actor_lr, critic_lr, ppo_epoch_env,
                 mini_batch_size_env, device)
policy_env.clip_param = 0.3

if run_mode == "train":
    policy_create = (obs_dim, act_dim, max_act, critic_obs_dim,
                     actor_lr, critic_lr, ppo_epoch, mini_batch_size)
    buffer = Buffer()
    buffer_adv = Buffer()
    buffer_env = Buffer_env(buffer_env_size)

    runner = Runner_use(buffer, buffer_adv, buffer_env, policy, policy_adv, policy_env, threading, reward_stop_n,
                 gamma, gae_lambda, min_lr, device,
                 episodes, episode_length, policy_create, save_epi_list,
                 start_train_data_num, env_train_epi, eval_epi, eval_times, save_file)

    text_func = log_func(env, runner, other_func)

    if load_file_train is not None:
        policy.load_net(load_file_train)

    if not os.path.exists(save_file):
        os.mkdir(save_file)

    (reward_list, reward_env_list, value_loss_list, policy_loss_list,
     eval_terminate_all, eval_return_all, train_info) = runner.run()

    eval_return_all = np.array(eval_return_all)
    eval_return_all = [np.mean(eval_return_all[eval_times * ii: eval_times * (ii + 1)])
                       for ii in range(eval_return_all.size // eval_times)]
    eval_terminate_all = np.array(eval_terminate_all)
    eval_terminate_all = [np.mean(eval_terminate_all[eval_times * ii: eval_times * (ii + 1)])
                       for ii in range(eval_terminate_all.size // eval_times)]

    ###########################################################
    # 存模型

    policy.save_net(save_file)
    policy_env.save_net(save_file, name="env")
    with open('{}/reward.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(reward_list)
    with open('{}/reward_env.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(reward_env_list)
    with open('{}/value_loss.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(value_loss_list)
    with open('{}/eval_terminate.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(eval_terminate_all)
    with open('{}/eval_return.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(eval_return_all)
    ##########################################################
    # 画图
    fig_all = []
    fig_name_all = []

    fig = plot_reward_arm(save_file, if_save=False, show_mode="no_show")
    fig_name = "rewards"
    fig_all.append(fig)
    fig_name_all.append(fig_name)
    fig = plot_regret(save_file, if_save=False, show_mode="no_show")
    fig_name = "regrets"
    fig_all.append(fig)
    fig_name_all.append(fig_name)
    fig = plot_value_loss(save_file, if_save=False, show_mode="no_show")
    fig_name = "value_loss"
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
    ##########################################################
    # 生成日志

    demo_file_path = __file__
    train_env_file_path = inspect.getfile(Env)
    network_file_path = inspect.getfile(Actor)
    policy_file_path = inspect.getfile(PPO)
    Buffer_file_path = inspect.getfile(Buffer)
    runner_file_path = inspect.getfile(Runner_use)
    save_file_path = save_file
    load_file_path = load_file_train

    file_info = {"demo_file_path": demo_file_path, "train_env_file_path": train_env_file_path,
                 "network_file_path": network_file_path, "policy_file_path": policy_file_path,
                 "Buffer_file_path": Buffer_file_path, "runner_file_path": runner_file_path,
                 "save_file_path": save_file_path, "load_file_path": load_file_path, }

    log_train(file_info, train_info, param_train, text_func,
              log_file_all, fig_all, fig_name_all)

#########################################################################################
elif run_mode == "test":
    policy.load_net(load_file_test)
    policy.prep_rollout()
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

        if env_reset_state == "difficult_stage":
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
            if cnt_done and contact:
                done = True
            if done:
                print(step)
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
