import time as t
import io
from multiprocessing import Lock, Value, Array, Queue, Process, queues
from datetime import datetime, timedelta
from collections import deque
from developsuit.DRL_utils.utils.MeadStd import *
from developsuit.DRL_utils.PPO import *
from developsuit.DRL_utils.NN.nn2 import *
from developsuit.envs.dynamic.env_gmm_dyn_1_2 import Env

lock = Lock()

# 加入了evaluator

def _t2n(x):
    return x.cpu().detach().numpy()

def get_nn_para(network):
    param_stream = io.BytesIO()
    param_stream.seek(0)
    torch.save(network.state_dict(), param_stream)
    param_stream.seek(0)
    network_para = param_stream.getvalue()

    return network_para

def load_nn_para(policy, actor_queue, critic_queue):
    para = io.BytesIO(actor_queue.get())
    para.seek(0)
    policy.actor.load_state_dict(torch.load(para, map_location="cpu", weights_only=True))
    para = io.BytesIO(critic_queue.get())
    para.seek(0)
    policy.critic.load_state_dict(torch.load(para, map_location="cpu", weights_only=True))

    return policy

def rollout_agent(policy, env, buffer, reward_scal, episode_length, all_step, gamma, gae_lambda, eval_flag):
    reward_epi = 0
    for i_step in range(episode_length):
        # 取robot观测
        obs = env.get_obs()
        obs = np.expand_dims(np.expand_dims(obs, axis=0), axis=0)
        if eval_flag == 0:
            buffer["obs"][i_step] = obs.copy()

        # 计算robot动作
        with torch.no_grad():
            actions, action_log_probs, action_norms = policy.get_actions(obs, deterministic=False)
            actions, action_log_probs, action_norms = \
                _t2n(actions), _t2n(action_log_probs), _t2n(action_norms)

        # critic观测
        if eval_flag == 0:
            buffer["critic_obs"][i_step] = obs.copy()
            with torch.no_grad():
                values = _t2n(policy.get_values(obs))

        # 运行环境，获得奖励，done
        if eval_flag == 0:
            rewards, dones, terminate, cnt = env.step(actions)
        else:
            rewards, dones, terminate, cnt = env.step(actions, test=True)
        dones = np.array([dones]).reshape([1, 1, 1])

        # 存数据
        rewards = rewards.reshape([1, 1, 1])
        if eval_flag == 0:
            rewards = reward_scal(rewards)
        reward_epi += rewards[0, 0, 0]

        if eval_flag == 0:
            buffer["actions"][i_step] = actions
            buffer["action_log_probs"][i_step] = action_log_probs
            buffer["action_norms"][i_step] = action_norms
            buffer["values"][i_step] = values
            buffer["rewards"][i_step] = rewards
            buffer["dones"][i_step] = dones

            with lock:
                all_step.value = all_step.value + 1

        if dones[0, 0, 0]:
            if eval_flag == 0:
                buffer["obs"] = buffer["obs"][0: i_step + 1]
                buffer["critic_obs"] = buffer["critic_obs"][0: i_step + 1]
                buffer["actions"] = buffer["actions"][0: i_step + 1]
                buffer["action_log_probs"] = buffer["action_log_probs"][0: i_step + 1]
                buffer["action_norms"] = buffer["action_norms"][0: i_step + 1]
                buffer["values"] = buffer["values"][0: i_step + 2]
                buffer["rewards"] = buffer["rewards"][0: i_step + 1]
                buffer["dones"] = buffer["dones"][0: i_step + 1]
            break

    if eval_flag == 0:
        # 计算return
        # 计算T+1的value
        obs_critic = np.expand_dims(np.expand_dims(env.get_obs(), axis=0), axis=0)
        with torch.no_grad():
            buffer["values"][-1] = _t2n(policy.get_values(obs_critic))
        # 计算 Q 值
        gae = 0.
        for step in reversed(range(buffer["rewards"].shape[0])):
            delta = buffer["rewards"][step] + gamma * buffer["values"][step + 1] * \
                    (1 - buffer["dones"][step]) - buffer["values"][step]
            if buffer["dones"][step, 0, 0, 0]:
                gae = 0.
            gae = delta + gamma * gae_lambda * gae
            buffer["returns"][step] = gae + buffer["values"][step]

        buffer["returns"] = buffer["returns"][0: buffer["rewards"].shape[0]]
        buffer["values"] = buffer["values"][0:-1]

    return buffer, reward_epi, terminate

def run(policy_create, policy_actor_queue, policy_critic_queue,
        buffer_queue, env_info_queue, r_scal_para_queue, eval_queue,
        kk, all_step, all_episode, reward_epi0, shared_array,
        finish_flag, stop_flag, eval_flag, seed, seed_policy):
    np.random.seed(seed)
    # 创建策略
    (obs_dim, act_dim, max_act, critic_obs_dim,
     actor_lr, critic_lr, ppo_epoch, mini_batch_size) = policy_create
    device = "cpu"

    actor = Actor(obs_dim, act_dim, max_act, device)
    critic = Critic(critic_obs_dim, device)
    policy = PPO(actor, critic, actor_lr, critic_lr, ppo_epoch, mini_batch_size, device, seed=seed_policy)

    # 创建环境
    env = Env(show_mode="no_show")

    # 取数
    (episode_length, gamma, gae_lambda, reward_stop_n) = shared_array
    episode_length = int(episode_length)
    # 创建reward_scal
    reward_scal = RewardScaling([1, 1, 1], gamma, reward_stop_n)
    n = 0

    while 1:
        if eval_flag[kk] == 0:
            # 加载模型参数
            policy = load_nn_para(policy, policy_actor_queue, policy_critic_queue)
            policy.prep_rollout()

            if n < reward_stop_n:
                [n, mean, S] = r_scal_para_queue.get()
                reward_scal.set(n, mean, S)
            reward_scal.reset()

            with lock:
                all_episode.value = all_episode.value + 1

        # 重置环境
        buffer = {"obs": np.zeros((episode_length, 1, 1, env.obs_dim_robot), dtype=np.float32),
                  "critic_obs": np.zeros((episode_length, 1, 1, env.obs_dim_robot), dtype=np.float32),
                  "actions": np.zeros((episode_length, 1, 1, env.action_dim_robot), dtype=np.float32),
                  "action_log_probs": np.zeros((episode_length, 1, 1, 1), dtype=np.float32),
                  "action_norms": np.zeros((episode_length, 1, 1, env.action_dim_robot), dtype=np.float32),
                  "values": np.zeros((episode_length + 1, 1, 1, 1), dtype=np.float32),
                  "rewards": np.zeros((episode_length, 1, 1, 1), dtype=np.float32),
                  "returns": np.zeros((episode_length, 1, 1, 1), dtype=np.float32),
                  "dones": np.zeros((episode_length, 1, 1, 1), dtype=np.float32)}

        # 初始化环境
        env_create_info = env_info_queue.get()

        # 主policy
        env.reset(env_create_info)
        buffer, reward_epi, terminate = rollout_agent(policy, env, buffer, reward_scal,
                                           episode_length, all_step, gamma, gae_lambda, eval_flag[kk])

        if eval_flag[kk] == 0:
            # 传到主线程
            buffer_queue.put(buffer)

            if kk == 0:
                reward_epi0.value = reward_epi

            # 传递reward_scal
            if n < reward_stop_n:
                para = reward_scal.get_para()
                r_scal_para_queue.put(para)
        else:
            eval_info = [terminate.reshape([]), reward_epi, kk]
            eval_queue.put(eval_info)

        # 结束
        finish_flag[kk] = 1
        while 1:
            if finish_flag[kk] == 1:
                t.sleep(0.1)
            else:
                break

        if stop_flag[kk] == 1:
            finish_flag[kk] = 2
            # 清除queue多余的数据
            while 1:
                try:
                    garbage = policy_actor_queue.get_nowait()
                except queues.Empty:
                    break
            while 1:
                try:
                    garbage = policy_critic_queue.get_nowait()
                except queues.Empty:
                    break
            # 等待数据被接收，接收到关闭指令再关闭
            while 1:
                if stop_flag[kk] == 2:
                    break
                else:
                    t.sleep(0.1)
            break


class Runner_sfl_dyn_1_eval:
    def __init__(self, buffer, policy, threading, reward_stop_n,
                 gamma, gae_lambda, min_lr, device, env_info_dim, update_sfl_epi, sfl_env_num, sfl_env_times,
                 sfl_env_save_num, explore_rate, episodes, episode_length, policy_create,
                 eval_epi, eval_times, save_epi_list, save_file):

        self.device = device
        self.buffer = buffer
        self.policy = policy
        self.threading = threading
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.min_lr = min_lr
        self.reward_stop_n = reward_stop_n

        self.env_info_dim = env_info_dim
        self.update_sfl_epi = update_sfl_epi
        self.sfl_env_num = sfl_env_num
        self.sfl_env_times = sfl_env_times
        self.sfl_env_save_num = sfl_env_save_num
        self.explore_rate = explore_rate

        self.episodes = episodes
        self.episode_length = episode_length
        self.policy_create = policy_create

        self.save_epi_list = np.array(save_epi_list, dtype=np.float32) - 1.
        self.save_file = save_file
        self.eval_epi = eval_epi
        self.eval_times = eval_times

        self.time_save = deque()
        self.reward_list = []
        self.value_loss_all = []
        self.policy_loss_all = []
        self.all_step = Value("i", 0)
        self.all_episode = Value("i", 0)
        self.reward_epi0 = Value("d", 0.0)
        self.r_scal_para = [0, 0, 0]

    def run(self):
        start_time = datetime.now()
        start_time_sec = t.time()
        self.time_save = deque(maxlen=50)
        eval_success_rate_all = []
        eval_return_avg_all = []
        buffer_env = {"env": np.array([]).reshape([-1, self.env_info_dim]),
                      "learnability": np.array([]).reshape([-1])}

        policy_actor_queue = Queue()
        policy_critic_queue = Queue()
        buffer_queue = Queue()
        eval_queue = Queue()
        env_info_queue = Queue()
        r_scal_para_queue = Queue()
        threads = []
        list_shared_arr = [self.episode_length, self.gamma, self.gae_lambda, self.reward_stop_n]
        shared_array = Array('f', len(list_shared_arr))
        for i in range(len(list_shared_arr)):
            shared_array[i] = float(list_shared_arr[i])
        finish_flag = Array('i', self.threading)
        for kk in range(self.threading):
            finish_flag[kk] = 0
        stop_flag = Array('i', self.threading)
        for kk in range(self.threading):
            stop_flag[kk] = 0
        eval_flag = Array('i', self.threading)
        for kk in range(self.threading):
            eval_flag[kk] = 0

        # 获取policy的参数
        policy_para_actor = get_nn_para(self.policy.actor)
        policy_para_critic = get_nn_para(self.policy.critic)
        # reward_scal_para
        for kk in range(self.threading):
            r_scal_para_queue.put(self.r_scal_para)

        # 第一次传递环境信息
        for ii in range(self.threading):
            env_info_queue.put(None)

        # 创建子进程
        for kk in range(self.threading):
            seed = np.random.randint(0, 2 ** 32 - 1)
            seed_policy = np.random.randint(0, 2 ** 32 - 1)
            thread = Process(target=run,
                             args=(self.policy_create, policy_actor_queue, policy_critic_queue,
                                   buffer_queue, env_info_queue, r_scal_para_queue, eval_queue,
                                   kk, self.all_step, self.all_episode, self.reward_epi0, shared_array,
                                   finish_flag, stop_flag, eval_flag, seed, seed_policy,))
            threads.append(thread)
            policy_actor_queue.put(policy_para_actor)
            policy_critic_queue.put(policy_para_critic)

            thread.start()

        # 开始循环
        for epi in range(self.episodes):
            t_start = t.time()
            self.policy.lr_decay(epi, self.episodes, self.min_lr)  # 更新更新率
            # 等待子进程
            while 1:
                if not all([finish_flag[kk] == 1 for kk in range(self.threading)]):
                    t.sleep(0.1)
                else:
                    break
            # 取数据
            buffer_all = []
            for kk in range(self.threading):
                buffer = buffer_queue.get()
                buffer_all.append(buffer)

            # 放入buffer
            self.buffer.insert(buffer_all)
            # 训练policy
            self.policy.prep_training()
            value_losses, policy_losses = self.policy.train(self.buffer, same_length=True)
            self.policy.prep_rollout()

            # 存数据
            self.value_loss_all.append(sum(value_losses)/len(value_losses))
            self.policy_loss_all.append(sum(policy_losses)/len(policy_losses))
            self.reward_list.append(self.reward_epi0.value)
            reward_epi = self.reward_epi0.value
            
            # 将参数传给子进程
            policy_para_actor = get_nn_para(self.policy.actor)
            policy_para_critic = get_nn_para(self.policy.critic)
            for _ in range(self.threading):
                policy_actor_queue.put(policy_para_actor)
                policy_critic_queue.put(policy_para_critic)

            # 更新reward_scal
            n_old, m_old, s_old = self.r_scal_para[0], self.r_scal_para[1], self.r_scal_para[2]
            if n_old < self.reward_stop_n:
                n, m, s = n_old * 1, m_old * 1, s_old * 1
                for kk in range(self.threading):
                    r_scal_para_kk = r_scal_para_queue.get()
                    # 和旧的联合
                    n_kk, m_kk, s_kk = r_scal_para_kk[0], r_scal_para_kk[1], r_scal_para_kk[2]
                    # 求单步的
                    n_kk_single = n_kk - n_old
                    m_kk_single = (n_kk * m_kk - n_old * m_old) / n_kk_single
                    s_kk_single = ((n_kk * s_kk - n_old * (s_old + (m_kk - m_old) ** 2)) / n_kk_single
                                   - (m_kk - m_kk_single) ** 2)
                    # 联合
                    n_new = n + n_kk_single
                    m_new = (n * m + n_kk_single * m_kk_single) / n_new
                    s_new = (n * (s + (m_new - m) ** 2) + n_kk_single * (
                                s_kk_single + (m_new - m_kk_single) ** 2)) / n_new
                    # 赋值
                    n, m, s = n_new * 1, m_new * 1, s_new * 1
                self.r_scal_para = [n, m, s]
                for kk in range(self.threading):
                    r_scal_para_queue.put(self.r_scal_para)

            # evaluate and update learnable level
            if epi % self.eval_epi == 0:
                eval_terminate_epi = []
                eval_return_epi = []
                for jj in range(self.eval_times // self.threading):
                    for kk in range(self.threading):
                        env_info_queue.put(None)
                        eval_flag[kk] = 1  # 开始eval
                        finish_flag[kk] = 0

                    while 1:
                        if not all([finish_flag[kk] == 1 for kk in range(self.threading)]):
                            t.sleep(0.1)
                        else:
                            break

                    for kk in range(self.threading):
                        eval_info = eval_queue.get()
                        if eval_info[0]:
                            eval_terminate_epi.append(1)
                        else:
                            eval_terminate_epi.append(0)
                        eval_return_epi.append(eval_info[1])

                for kk in range(self.threading):
                    eval_flag[kk] = 0

                eval_success_rate_all += [np.mean(np.array(eval_terminate_epi))]
                eval_return_avg_all += [np.mean(np.array(eval_return_epi))]

            if epi % self.update_sfl_epi == 0 and epi > 0:
                # 清空buffer_env
                buffer_env = {"env": np.array([]).reshape([-1, self.env_info_dim]),
                              "learnability": np.array([]).reshape([-1])}
                for jj in range(self.sfl_env_num // self.threading):
                    eval_terminate_epi_each_thrd = np.zeros([self.threading])
                    env_info_update_sfl = np.random.rand(self.threading, self.env_info_dim)  # 初始化环境
                    for ij in range(self.sfl_env_times):  #每个环境测试多次
                        for kk in range(self.threading):
                            env_create_info_norm = env_info_update_sfl[kk]
                            env_info_queue.put(env_create_info_norm)
                            eval_flag[kk] = 1  # 开始eval
                            finish_flag[kk] = 0

                        while 1:
                            if not all([finish_flag[kk] == 1 for kk in range(self.threading)]):
                                t.sleep(0.1)
                            else:
                                break

                        for kk in range(self.threading):
                            eval_info = eval_queue.get()
                            if eval_info[0]:
                                eval_terminate_epi_each_thrd[eval_info[2]] += 1

                    # 每个环境均测试完
                    # 计算learnability
                    env_success_rate_update_sfl = eval_terminate_epi_each_thrd / self.sfl_env_times
                    env_learnability = env_success_rate_update_sfl * (1 - env_success_rate_update_sfl)
                    env_learnability = env_learnability.reshape([-1])
                    # 存入buffer
                    buffer_env["env"] = np.vstack((buffer_env["env"], env_info_update_sfl))
                    buffer_env["learnability"] = np.hstack((buffer_env["learnability"], env_learnability))

                # 全部测试完，排序，仅留下靠前的
                index_big_to_small = np.argsort(-buffer_env["learnability"])  # argsort是从小到大排，所以加了负号
                buffer_env["env"] = buffer_env["env"][index_big_to_small[:self.sfl_env_save_num]]
                buffer_env["learnability"] = buffer_env["learnability"][index_big_to_small[:self.sfl_env_save_num]]

                for kk in range(self.threading):
                    eval_flag[kk] = 0

            # 下一次循环的环境
            if buffer_env["env"].size <= 0:
                # buffer_env 未被更新，无法从中取元素
                for ii in range(self.threading):
                    env_info_queue.put(None)
            else:
                # 从 buffer_env 中取环境
                assert buffer_env["env"].shape[0] == self.sfl_env_save_num  # 检测 buffer_env 中元素个数是否满足要求
                for ii in range(self.threading):
                    if np.random.rand() < self.explore_rate:
                        env_info_queue.put(None)
                    else:
                        index = np.random.choice(np.arange(self.sfl_env_save_num)).reshape([])
                        env_info_queue.put(buffer_env["env"][index])

            # 输出日志
            if buffer_env["learnability"].size > 0:
                self.log_epi(t_start, epi, reward_epi, buffer_env["learnability"][-1])
            else:
                self.log_epi(t_start, epi, reward_epi, min_save_learnability=0)

            # 保存中间数
            if np.any((self.save_epi_list - epi) == 0):
                self.policy.save_net(self.save_file, name="_" + str(epi + 1))

            # 继续进程
            with lock:
                for kk in range(self.threading):
                    if epi == self.episodes - 1:
                        # 结束子进程
                        stop_flag[kk] = 1
                    finish_flag[kk] = 0

        # 等待所有子进程发送信息完毕
        while 1:
            if not all([finish_flag[kk] == 2 for kk in range(self.threading)]):
                t.sleep(0.1)
            else:
                break
        while 1:
            try:
                garbage = buffer_queue.get_nowait()
            except queues.Empty:
                break
        while 1:
            try:
                garbage = r_scal_para_queue.get_nowait()
            except queues.Empty:
                break
        while 1:
            try:
                garbage = env_info_queue.get_nowait()
            except queues.Empty:
                break
        while 1:
            try:
                garbage = eval_queue.get_nowait()
            except queues.Empty:
                break
        # 确保清除所有内存后，再关闭子进程
        with lock:
            for kk in range(self.threading):
                stop_flag[kk] = 2
        for kk in range(self.threading):
            threads[kk].join()
            threads[kk].close()

        end_time = datetime.now()
        end_time_sec = t.time()
        t_all = end_time_sec - start_time_sec
        hours = t_all // 3600
        minutes = (t_all - 3600 * hours) // 60
        seconds = (t_all - 3600 * hours - 60 * minutes) // 1

        formatted_start_time = start_time.strftime("%Y-%m-%d %H:%M:%S")
        formatted_end_time = end_time.strftime("%Y-%m-%d %H:%M:%S")

        train_info = ""
        train_info += "训练开始时间为：{}".format(formatted_start_time) + "\n"
        train_info += "训练结束时间为：{}".format(formatted_end_time) + "\n"
        train_info += "共训练{:d}个循环，共执行{:d}个步长，总训练时间为：{:.0f}h:{:.0f}m:{:.0f}s，平均单循环时间：{:.3f}s\n".format(
            self.all_episode.value, self.all_step.value, hours, minutes, seconds, t_all / self.episodes
        )
        train_info += "reward_scale_parameter: n = {:d}, m = {:.4f}, s = {:.4f}\n".format(
            self.r_scal_para[0], self.r_scal_para[1], self.r_scal_para[2])

        print(train_info)

        return (self.reward_list, self.value_loss_all, self.policy_loss_all,
                eval_success_rate_all, eval_return_avg_all, train_info)

    def log_epi(self, t_start, episode, reward_epi, min_save_learnability):
        self.time_save.append(t_start)
        episode = int(episode)
        t_end = t.time()
        t_epi = t_end - t_start
        t_nepi = t_end - self.time_save[0]
        t_left = t_nepi * (self.episodes - 1 - episode) / len(self.time_save)
        t_h = t_left // 3600
        t_m = (t_left - 3600 * t_h) // 60
        t_s = (t_left - 3600 * t_h - 60 * t_m) // 1
        predict_end_time = datetime.now() + timedelta(seconds=t_left)
        formatted_predict_end_time = predict_end_time.strftime("%Y年%m月%d日 %H时%M分%S秒")
        if episode % 5 == 0:
            print("回合{}，奖励：{:.4f}，存入最小学习性：{:.3f}，单步时间：{:.3f}s，预计剩余时间：{:.0f}h:{:.0f}m:{:.0f}s,"
                  " 预计完成时间: {}"
                  .format(episode, reward_epi, min_save_learnability, t_epi, t_h, t_m, t_s,
                          formatted_predict_end_time,))

