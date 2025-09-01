from developsuit.utils.transform_utils import *
from developsuit.utils.dis_polygon import *
from .single_arm_dynobs import SingleArmDynObs


class Env(SingleArmDynObs):
    def __init__(self, show_mode="no_show"):
        g = np.array([0, 0, -9.8])
        # g = np.array([0, 0, -1.6])
        super().__init__(show_mode=show_mode, obstacle_have=True, obstacle_size_mode="random",
                         obstacle_pos_mode="dyn", g=g)
        self.easy_state_count = None
        self.difficult_state_count = None
        self.target_end = None
        self.dis_t_old = None

        self.obs_dim_robot = 23
        self.action_dim_robot = 7
        self.obs_critic_dim = self.obs_dim_robot
        self.arm_vel_max_step = np.array([0.03] * self.arm.num_joints)
        self.action_max = self.arm_vel_max_step
        self.env_create_info_size = 9

        # self.max_obs_dis = 1.5  # 相对于基座
        self.target_range = np.array([[0.3, 0.55], [-0.3, 0.3], [0.1, 0.2]])
        self.goal_space = np.array([[0.3, 0.55], [-0.3, 0.3], [0.1, 0.2]])

        self.rdm_pos_range = np.array([[0.2, 0.45],
                                       [-0.4, 0.4],
                                       [1.00, 1.1], ]) #  随机初始化的范围
        self.norm_pos_range = np.array([[0.2, 0.45], [-0.8, 0.8], [0., 1.5]]) #  过程中归一化的范围
        self.rdm_size_range = np.array([[0.03, 0.03], ])
        self.obstacle_arena.set_property(rdm_pos_range=self.rdm_pos_range, rdm_size_range=self.rdm_size_range)

        self.obs_freeze_step_max = 50
        self.rdm_vel_range = np.array([[0., 0.], [-1., 1.], [-1., 1.]]) #  随机初始化的范围
        self.norm_vel_range = np.array([[-1., 1.], [-1., 1.], [-6., 1.]])  # 过程中归一化的范围

        self.add_space(self.goal_space, color=np.array([0.0, 0.0, 0.5]), alpha=0.1)
        self.add_space(self.rdm_pos_range, color=np.array([0.0, 0.5, 0.0]), alpha=0.1)

    def reset(self, env_info_norm=None):
        x_min = self.target_range[0, 0]
        y_min = self.target_range[1, 0]
        z_min = self.target_range[2, 0]
        x_range = self.target_range[0, 1] - x_min
        y_range = self.target_range[1, 1] - y_min
        z_range = self.target_range[2, 1] - z_min
        if env_info_norm is None:
            super().init_env()

            good_target = False
            for ii in range(50):
                self.target_end = (np.array([x_range, y_range, z_range]) * np.random.rand(3)
                                   + np.array([x_min, y_min, z_min]))
                for jj in range(10):
                    dis_obs = (np.linalg.norm(self.target_end - self.obstacle_pos, axis=1) - 0.1
                               - self.obstacle_size[:, 0])
                    if np.min(dis_obs) < 0:
                        index = np.argmin(dis_obs)
                        self.target_end = ((self.target_end - self.obstacle_pos[index, :])
                                           / np.linalg.norm(self.target_end - self.obstacle_pos[index, :])
                                           * (0.1 + self.obstacle_size[index, 0] + 1e-4)
                                           + self.obstacle_pos[index, :]
                                           )
                    elif ((self.target_range[:, 0] < self.target_end).all()
                          and (self.target_end < self.target_range[:, 1]).all()):
                        good_target = True
                        break
                    else:
                        good_target = False
                        break
                if good_target:
                    break
        elif type(env_info_norm) == str:
            if env_info_norm == "edge":
                super().init_env()
                self.target_end = (np.array([x_range, y_range, z_range]) * np.random.rand(3)
                                   + np.array([x_min, y_min, z_min]))
                Aback = y_range * z_range
                Aleft = x_range * z_range
                Aright = x_range * z_range
                Abottom = x_range * y_range
                Aall = Aback + Aleft + Aright + Abottom
                face_probs = [Aback / Aall, Aleft / Aall, Aright / Aall, Abottom / Aall]
                face = np.random.choice([0, 1, 2, 3], p=face_probs)
                if face == 0:
                    # back
                    self.target_end[0] = self.target_range[0, 1]
                elif face == 1:
                    # left
                    self.target_end[1] = self.target_range[1, 1]
                elif face == 2:
                    # right
                    self.target_end[1] = self.target_range[1, 0]
                elif face == 3:
                    # bottom
                    self.target_end[2] = self.target_range[2, 0]
        else:
            env_info = self.env_info_from_norm(env_info_norm.reshape([-1]))
            target_end, obs_pos, obs_velyz, obs_freeze_step = (
                env_info[:, 0:3], env_info[:, 3:6], env_info[:, 6:8], env_info[:, 8:9])
            # 初始速度加上x轴
            obs_ini_vel = np.hstack((np.zeros([1]), obs_velyz.reshape([-1]))).reshape([1, 3])

            # 初始化环境
            super().init_env(obs_pos=obs_pos, obs_size=self.rdm_size_range[0, 0].reshape([-1, 1]),
                             obs_freeze_step=obs_freeze_step, obs_ini_vel=obs_ini_vel)

            self.target_end = target_end.reshape([-1])

        self.physics.bind(self.mocap_t).mocap_pos[:] = (
            np.array([self.target_end[0], self.target_end[1], self.target_end[2]]))

        target_ref_end = self.target_end - self.arm_xpos
        self.dis_t_old = np.linalg.norm(target_ref_end, axis=1)

    def step(self, action, test=False):
        action = action.reshape([1, -1])
        self.robots_ctrl(joint_steps=action)
        self.physics_step()

        reward, flag_arrive, cnt = self.get_reward(action, test)
        done = np.logical_and(flag_arrive, self.is_cnt_obs_ground)
        terminate = done.copy()

        R_terminate = 15
        if terminate[0]:
            reward += R_terminate

        return reward, done, terminate, cnt

    def env_info(self):
        if not self.in_goal_space(self.arm_xpos[0]):
            return None

        # 目标位置
        arm_xpos_norm = ((self.arm_xpos[0] - self.goal_space[:, 0]) /
                           (self.goal_space[:, 1] - self.goal_space[:, 0]) * 2 - 1).reshape([-1, 3])
        # 障碍物位置
        obs_pos_norm = ((self.obs_ini_pos.reshape([-1]) - self.norm_pos_range[:, 0]) /
                        (self.norm_pos_range[:, 1] - self.norm_pos_range[:, 0]) * 2 - 1).reshape([-1, 3])
        # 释放速度
        obs_vel = self.obs_ini_vel.reshape([-1])
        obs_velyz = obs_vel[1:3]
        obs_velyz_norm = ((obs_velyz - self.norm_vel_range[1:3, 0]) /
                          (self.norm_vel_range[1:3, 1] - self.norm_vel_range[1:3, 0]) * 2 - 1).reshape([-1, 2])
        # 释放时间
        obs_freeze_step_norm = np.array([self.obs_freeze_step / self.obs_freeze_step_max * 2 - 1]).reshape([-1, 1])

        data = np.hstack((arm_xpos_norm, obs_pos_norm, obs_velyz_norm, obs_freeze_step_norm))

        return data

    def env_info_from_norm(self, env_info_norm):
        env_info_norm = env_info_norm.reshape([-1, 9])
        # 目标位置
        target_end_norm = env_info_norm[:, 0:3]
        target_end = target_end_norm * (self.goal_space[:, 1] - self.goal_space[:, 0]) / 2 \
                     + (self.goal_space[:, 1] + self.goal_space[:, 0]) / 2
        # 障碍物位置
        obs_pos_norm = env_info_norm[:, 3:6]
        obs_pos = obs_pos_norm * (self.rdm_pos_range[:, 1] - self.rdm_pos_range[:, 0]) / 2 \
                  + (self.rdm_pos_range[:, 1] + self.rdm_pos_range[:, 0]) / 2
        # 释放速度
        obs_vel_yz_norm = env_info_norm[:, 6:8]
        obs_velyz = obs_vel_yz_norm * (self.rdm_vel_range[1:3, 1] - self.rdm_vel_range[1:3, 0]) / 2 \
                        + (self.rdm_vel_range[1:3, 1] + self.rdm_vel_range[1:3, 0]) / 2
        # 释放时间
        obs_freeze_step_norm = env_info_norm[:, 8:9]
        obs_freeze_step = (obs_freeze_step_norm + 1) * self.obs_freeze_step_max / 2

        env_info = np.hstack((target_end, obs_pos, obs_velyz, obs_freeze_step))

        return env_info

    def env_info2norm(self, env_info):
        env_info = env_info.reshape([-1, 9])
        # 目标位置
        target_end = env_info[:, 0:3]
        target_end_norm = ((target_end - self.goal_space[:, 0]) /
                           (self.goal_space[:, 1] - self.goal_space[:, 0]) * 2 - 1).reshape([-1, 3])
        # 障碍物位置
        obs_pos = env_info[:, 3:6]
        obs_pos_norm = ((obs_pos - self.rdm_pos_range[:, 0]) /
                        (self.rdm_pos_range[:, 1] - self.rdm_pos_range[:, 0]) * 2 - 1).reshape([-1, 3])
        # 释放速度
        obs_vel_yz = env_info[:, 6:8]
        obs_velyz_norm = ((obs_vel_yz - self.rdm_vel_range[1:3, 0]) /
                        (self.rdm_vel_range[1:3, 1] - self.rdm_vel_range[1:3, 0]) * 2 - 1).reshape([-1, 2])
        # 释放时间
        obs_freeze_step = env_info[:, 8:9]
        obs_freeze_step_norm = (obs_freeze_step / self.obs_freeze_step_max * 2 - 1).reshape([-1, 1])

        env_info_norm = np.vstack((target_end_norm, obs_pos_norm, obs_velyz_norm, obs_freeze_step_norm))

        return env_info_norm

    def in_goal_space(self, pos):
        pos = pos.reshape([-1])
        if (self.goal_space[:, 0] < pos).all() and (pos < self.goal_space[:, 1]).all():
            return True
        else:
            return False

    def add_space(self, space, color, alpha):
        space = space.reshape([3, 2])
        pos = np.mean(space, axis=1)
        size = space[:, 1] - pos
        color = color.reshape([3])

        space = self._arena.mjcf_model.worldbody.add("body", mocap=True)
        space.add(
            "geom",
            type="box",
            size=[size[0], size[1], size[2]],
            rgba=[color[0], color[1], color[2], alpha],
            conaffinity=0,
            contype=0,
            pos=[pos[0], pos[1], pos[2]],
            quat=[1, 0, 0, 0],
        )

    def get_obs(self):
        # 机器人关节角[7]
        arm_qpos = self.arm_qpos.reshape([-1]) / m.pi
        # 机器人关节角速度[7]
        arm_qvel = self.arm_qvel.reshape([-1]) / m.pi
        # 目标相对位置 [3] 相对于基座
        target_pos = ((self.target_end - self.goal_space[:, 0]) /
                           (self.goal_space[:, 1] - self.goal_space[:, 0]) * 2 - 1).reshape([-1])
        # 障碍物信息 [6] 相对于基座
        obs_pos_rel = ((self.obstacle_pos[0, :] - self.norm_pos_range[:, 0]) /
         (self.norm_pos_range[:, 1] - self.norm_pos_range[:, 0]) * 2 - 1).reshape([-1])  # 相对于基座
        obs_vel_rel = ((self.obstacle_vel[0, :] - self.norm_vel_range[:, 0]) /
                       (self.norm_vel_range[:, 1] - self.norm_vel_range[:, 0]) * 2 - 1).reshape([-1])  # 相对于基座

        observation = np.hstack((arm_qpos, arm_qvel, target_pos, obs_pos_rel, obs_vel_rel))

        return observation.reshape([-1])

    def get_reward(self, action, test=False):
        # 到达奖励
        R_T, flag_arrive, dis_t = self.get_reward_arrive(test)
        self.dis_t_old = dis_t.copy()

        # 动作奖励
        R_A = self.get_reward_action(action)

        # 障碍奖励
        R_obstacle, cnt = self.get_reward_robot_obs()

        reward = R_T + R_obstacle + R_A
        reward /= 3

        return reward, flag_arrive, cnt

    def get_reward_arrive(self, test=False):
        if test:
            dis_min_t = 0.05
        else:
            dis_min_t = 0.02
        R_Arrive = 1
        c_T, c_T2, c_T3 = 1, 0, -0.3

        # 算每个follower的目标位置
        target_ref_end = self.target_end - self.arm_xpos
        dis_t = np.linalg.norm(target_ref_end, axis=1)

        R_T = np.zeros([1])
        # self.dis_t_old - dis_t > 0
        logic1 = (self.dis_t_old - dis_t) > 0
        R_T[logic1] = 100 * (self.dis_t_old - dis_t)[logic1]
        R_T[logic1] = np.clip(R_T[logic1], -1e6, 1)
        # self.dis_t_old - dis_t <= 0, dis_t_ii < delta
        logic2 = (self.dis_t_old - dis_t) <= 0
        R_T[logic2] = -c_T * dis_t[logic2] ** 2 / 2 + c_T3

        # dis_t < dis_min_t
        R_T[dis_t < dis_min_t] = R_Arrive

        flag_arrive = np.array([False])
        # dis_t < dis_min_t
        flag_arrive[dis_t < dis_min_t] = True

        return R_T, flag_arrive, dis_t

    def get_reward_action(self, action):
        c_A = 20
        R_A = - c_A *  np.linalg.norm(action)

        return R_A

    def get_reward_robot_obs(self):
        safe_dis = 0.1
        delta_o1, delta_o2, delta_o3 = 0.1, 0.4, 0.2
        c_O = 1 / 1
        R_Is_Cnt = -25

        # 保持安全距离
        obs_dis_safe = self.obs_dis - safe_dis

        # 障碍奖励
        dis_obstacle = np.min(obs_dis_safe, keepdims=True)
        R_obstacle = np.zeros([1])

        # dis_obstacle < delta_o1
        logic1 = dis_obstacle < delta_o1
        R_obstacle[logic1] = -0.5 * (
                1 / (delta_o1 + delta_o3) - 1 / (delta_o2 + delta_o3)) ** 2
        # dis_obstacle < delta_o2
        logic2 = np.logical_and(delta_o1 <= dis_obstacle, dis_obstacle < delta_o2)
        R_obstacle[logic2] = -0.5 * (1 / (dis_obstacle[logic2] + delta_o3) - 1 / (delta_o2 + delta_o3)) ** 2

        R_obstacle *= c_O

        # 小于safe dis
        R_obstacle[dis_obstacle <= 0] += R_Is_Cnt
        if np.sum(dis_obstacle <= 0) > 0:
            cnt = True
        else:
            cnt = False

        return R_obstacle, cnt
