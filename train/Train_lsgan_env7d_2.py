import csv
import inspect
import time
from developsuit.DRL_utils.PPO.Policy import *
from developsuit.DRL_utils.NN.nn1 import *
from developsuit.DRL_utils.Buffer.buffer1 import Buffer
from developsuit.DRL_utils.GAN.lsgan import *
from developsuit.DRL_utils.NN.nn_gan import *
from developsuit.DRL_utils.Buffer.buffer_gan import Buffer_gan
from developsuit.DRL_utils.runner.runner_thrd_gan.runner_lsgan_env2 import Runner_lsgan_env2 as Runner_use
from developsuit.DRL_utils.runner.runner_thrd_gan.runner_lsgan_env2 import run
from developsuit.envs.env7d_gan_2 import Env
from developsuit.utils.plot_utils import *
from developsuit.utils.log_train import *
from testfile.plot_dis_loss import plot_dis_loss
from testfile.plot_gen_loss import plot_gen_loss
from testfile.plot_track import run_save_track
from testfile.plot_reward_arm import plot_reward_arm

# 注意修改runner中的env
run_mode = "train"
# run_mode = "test"
# run_mode = "plot_track"

load_file_test = "../result/gan/401-lsgan/"

load_file_train = "../result/7d/301/"
load_file_train = None

save_file = "../result/gan/401-lsgan/"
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
cnt_done = False
if_filter = True
gen_activate = False
gen_activate = True

if success_ratio_test:
    done_stop = True
    done_sleep = True
    cnt_done = True
    show_mode = "no_show"

log_file_all = "../log/gan/"
###########################################################
actor_lr = 1e-4
critic_lr = 3e-4
min_lr = 0
reward_stop_n = 1e5
gamma = 0.98
gae_lambda = 0.98
device = torch.device("cuda")

lr_gan = 2e-4
gan_epoch = 50
batch_size_gan = 256
n_critic_gan = 1
gan_low_rate = 0.2
gan_high_rate = 0.8
gan_buffer_size = 1e5
pre_train_epoch = 80
start_train_num = 5000

ppo_epoch = 80
data_chunk_length = 80
threading = 10
episodes = 15000
episode_length = 800

env = Env(show_mode=show_mode)

param_train = {"threading": threading, "episodes": episodes, "episode_length": episode_length,
               "actor_lr": actor_lr, "critic_lr": critic_lr, "min_lr": min_lr, "data_chunk_length": data_chunk_length,
               "gamma": gamma, "gae_lambda": gae_lambda, "ppo_epoch": ppo_epoch,
               }

ohter_func = [run]

obs_dim = env.obs_dim_robot
act_dim = env.action_dim_robot
critic_obs_dim = env.obs_critic_dim
max_act = env.action_max

gen_input_size = 32
env_create_info_size = env.env_create_info_size

actor = Actor(obs_dim, act_dim, max_act, device)
critic = Critic(critic_obs_dim, device)
policy = PPO(actor, critic, actor_lr, critic_lr, ppo_epoch, data_chunk_length, device)

if run_mode == "train":
    policy_create = (obs_dim, act_dim, max_act, critic_obs_dim,
                     actor_lr, critic_lr, ppo_epoch, data_chunk_length)
    buffer = Buffer()

    gen = Generator(gen_input_size, env_create_info_size, device)
    dis = Discriminator(env_create_info_size, device)
    gan = lsgan(gen, dis, lr_gan, n_critic_gan, gan_epoch, batch_size_gan, device)
    gen_create = (gen_input_size, env_create_info_size, gan_low_rate, gan_high_rate)

    buffer_gan = Buffer_gan(gan_buffer_size, env_create_info_size)

    runner = Runner_use(buffer, buffer_gan, policy, gan, threading, reward_stop_n, gamma, gae_lambda, min_lr, device,
                        episodes, episode_length, policy_create, gen_create, pre_train_epoch, start_train_num)

    text_func = log_func(env, runner, ohter_func)

    if load_file_train is not None:
        policy.load_net(load_file_train)

    if not os.path.exists(save_file):
        os.mkdir(save_file)

    (reward_list, value_loss_list, policy_loss_list, gen_loss_list, dis_loss_list, train_info) = runner.run()

    ###########################################################
    # 存模型

    policy.save_net(save_file)
    gan.save_net(save_file)
    with open('{}/reward_pl.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(reward_list)
    with open('{}/gen_loss.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(gen_loss_list)
    with open('{}/dis_loss.csv'.format(save_file), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(dis_loss_list)

    ##########################################################
    # 画图
    fig_all = []
    fig_name_all = []

    fig = plot_reward_arm(save_file, if_save=False, show_mode="no_show")
    fig_name = "rewards"
    fig_all.append(fig)
    fig_name_all.append(fig_name)

    fig = plot_gen_loss(save_file, if_save=False, show_mode="no_show")
    fig_name = "gen_loss"
    fig_all.append(fig)
    fig_name_all.append(fig_name)

    fig = plot_dis_loss(save_file, if_save=False, show_mode="no_show")
    fig_name = "dis_loss"
    fig_all.append(fig)
    fig_name_all.append(fig_name)

    ##########################################################
    # 生成日志

    demo_file_path = __file__
    train_env_file_path = inspect.getfile(Env)
    network_file_path = inspect.getfile(Actor)
    policy_file_path = inspect.getfile(PPO)
    gan_file_path = inspect.getfile(lsgan)
    gan_network_file_path = inspect.getfile(Generator)
    Buffer_file_path = inspect.getfile(Buffer)
    runner_file_path = inspect.getfile(Runner_use)
    save_file_path = save_file
    load_file_path = load_file_train

    file_info = {"demo_file_path": demo_file_path, "train_env_file_path": train_env_file_path,
                 "network_file_path": network_file_path, "policy_file_path": policy_file_path,
                 "gan_file_path": gan_file_path, "gan_network_file_path": gan_network_file_path,
                 "Buffer_file_path": Buffer_file_path, "runner_file_path": runner_file_path,
                 "save_file_path": save_file_path, "load_file_path": load_file_path, }

    log_train(file_info, train_info, param_train, text_func,
              log_file_all, fig_all, fig_name_all)

#########################################################################################
elif run_mode == "test":
    policy.load_net(load_file_test)
    policy.prep_rollout()
    gen = Generator(gen_input_size, env_create_info_size, device)
    gen.load_state_dict(torch.load(load_file_test + "gen.pth", map_location='cuda', weights_only=True))
    gen.eval()

    reward_pl = [0] * episodes  # 记录每回合奖励总和
    dis_min_r_all = [0] * episodes
    success = 0
    for episode in range(episodes):
        if gen_activate:
            z = torch.randn([1, gen_input_size], dtype=torch.float32, device=device)
            with torch.no_grad():
                env_create_info = gen(z)
                env_create_info = env_create_info.cpu().numpy()
            env_create_info = env_create_info.reshape([-1])
            env.reset(env_create_info)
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
                policy.prep_rollout()
                actions, _, _ = policy.get_actions(obs, deterministic=deterministic_test)
                actions = actions.detach().cpu().numpy()
            # step
            reward, done, terminate = env.step(actions, test=True)
            reward_total += reward.mean()
            if step == episode_length - 1:
                done = True
            if env.cnt_id.size != 0:
                contact = True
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

        reward_pl[episode] = reward_total
        print("Episode {}，成功率：{:.2f}%，奖励：{}, cnt_robot: {}".format(
            episode, success / (episode + 1) * 100, reward_total, contact))
    print("成功率为：{:.2f}%".format(success / episodes * 100))

elif run_mode == "plot_track":
    env = Env(show_mode=show_mode)
    policy.load_net(load_file_test)
    policy.prep_rollout()

    # run_save_track(env, policy, policy_g, episode_length_g, n_global_get_act_g, deterministic_test,
    #                cnt_done, done_stop, done_sleep, if_filter=if_filter, save_file=save_file_trackfig)
