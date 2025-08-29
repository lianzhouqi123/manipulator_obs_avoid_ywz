from developsuit.utils.transform_utils import *
from developsuit.utils.dis_polygon import *
from developsuit.envs.single_arm7d_obsavoid import SingleArm7dObsAvoid


# 加入目标姿态
class Env(SingleArm7dObsAvoid):
    def __init__(self, show_mode="no_show"):
        super().__init__(show_mode=show_mode, obstacle_have=True, obstacle_size_mode="random",
                         obstacle_pos_mode="fixed", fix_obs_arena_name=None)
        self.dis_t_pose_old = None
        self.target_end_mat = None
        self.target_end = None
        self.dis_t_old = None

        self.obs_dim_robot = 21
        self.action_dim_robot = 7
        self.obs_critic_dim = self.obs_dim_robot
        self.arm_vel_max_step = np.array([0.01] * self.arm.num_joints)
        self.action_max = self.arm_vel_max_step

        self.max_obs_dis = 1.5  # 相对于基座
        self.target_range = np.array([[0.5, 0.7], [-0.2, 0.2], [0.3, 0.6]])

    def reset(self):
        super().init_env()

        x_min = self.target_range[0, 0]
        y_min = self.target_range[1, 0]
        z_min = self.target_range[2, 0]
        x_range = self.target_range[0, 1] - x_min
        y_range = self.target_range[1, 1] - y_min
        z_range = self.target_range[2, 1] - z_min

        good_target = False
        for ii in range(50):
            self.target_end = (np.array([x_range, y_range, z_range]) * np.random.rand(3)
                               + np.array([x_min, y_min, z_min]))
            for jj in range(10):
                dis_obs = (np.linalg.norm(self.target_end - self.obstacle_pos, axis=1) - 0.4
                           - self.obstacle_size[:, 0])
                if np.min(dis_obs) < 0:
                    index = np.argmin(dis_obs)
                    self.target_end = ((self.target_end - self.obstacle_pos[index, :])
                                         / np.linalg.norm(self.target_end - self.obstacle_pos[index, :])
                                         * (0.4 + self.obstacle_size[index, 0] + 1e-4)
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

        target_ref = self.target_end - np.array([0., 0., 0.333 + 0.4])
        thetaz = m.atan2(target_ref[1], target_ref[0])
        thetay = m.atan2(target_ref[2], (target_ref[0]**2 + target_ref[1]**2)**0.5)
        self.target_end_mat = roty(thetay - m.pi / 2) @ rotz(m.pi - thetaz)

        self.physics.bind(self.mocap_t).mocap_pos[:] = (
            np.array([self.target_end[0], self.target_end[1], self.target_end[2]]))

        target_ref_end = self.target_end - self.arm_xpos
        self.dis_t_old = np.linalg.norm(target_ref_end, axis=1)

        cos_dis_pose = (np.trace(self.target_end_mat.T * self.arm_xmat) - 1) / 2
        if cos_dis_pose > 1.:
            cos_dis_pose = 1.
        elif cos_dis_pose < -1:
            cos_dis_pose = -1

        self.dis_t_pose_old = np.acos(cos_dis_pose).reshape([1]) / m.pi

    def step(self, action, test=False):
        action = action.reshape([1, -1])
        self.robots_ctrl(joint_steps=action)
        self.physics_step()

        reward, flag_arrive = self.get_reward(test)
        done = flag_arrive
        terminate = flag_arrive

        return reward, done, terminate

    def get_obs(self):
        obstacle_pos = self.obstacle_pos
        obstacle_size = self.obstacle_size
        # 机器人关节角[7]
        arm_qpos = self.arm_qpos.reshape([-1]) / m.pi
        # 机器人关节角速度[7]
        arm_qvel = self.arm_qvel.reshape([-1]) / m.pi
        # 目标相对位置 [3] 相对于基座
        target_pos = self.target_end.reshape([-1])
        # 障碍物信息（圆柱体） [3 + 6d] 相对于基座
        dis_obs = np.min(np.linalg.norm(obstacle_pos, axis=1) - obstacle_size[:, 0])  # 相对于基座
        obs_info = []
        obs_pos_rel = obstacle_pos[0, :]  # 相对于基座
        if dis_obs > self.max_obs_dis:
            pos = - target_pos / np.linalg.norm(target_pos) * self.max_obs_dis
            obs_info.append(pos)
            obs_info.append(0.01)
        else:
            obs_info.append(obs_pos_rel)
            obs_info.append(obstacle_size[0, 0])

        obs_info = np.hstack(obs_info)

        observation = np.hstack((arm_qpos, arm_qvel, target_pos, obs_info))

        return observation.reshape([-1])

    def get_reward(self, test=False):
        R_Is_Cnt = -10

        # 到达奖励
        R_T, flag_arrive_t, dis_t = self.get_reward_arrive(test)
        self.dis_t_old = dis_t.copy()

        # 姿态奖励
        R_p, flag_arrive_p, dis_t_pose = self.get_reward_pose(test)
        self.dis_t_pose_old = dis_t_pose.copy()

        if np.logical_and(flag_arrive_t, flag_arrive_p).all():
            flag_arrive = True
            R_arrive = 10
        else:
            flag_arrive = False
            R_arrive = 0

        # R_Cnt 碰撞奖励
        if self.cnt_id.size != 0:
            R_Cnt = np.array([R_Is_Cnt])
        else:
            R_Cnt = np.zeros([1])

        # 障碍奖励
        R_obstacle = self.get_reward_robot_obs()

        reward = R_T + R_obstacle + R_Cnt + R_p + R_arrive
        reward[flag_arrive] = (R_T + R_p + R_arrive)[flag_arrive]

        return reward, flag_arrive

    def get_reward_arrive(self, test=False):
        if test:
            dis_min_t = 0.05
        else:
            dis_min_t = 0.02
        R_Arrive = 0
        c_T, c_T2, c_T3 = 3, 0, -2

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
        # R_T[dis_t < dis_min_t] = R_Arrive

        flag_arrive = np.array([False])
        # dis_t < dis_min_t
        flag_arrive[dis_t < dis_min_t] = True

        return R_T, flag_arrive, dis_t

    def get_reward_pose(self, test=False):
        if test:
            dis_min_t_pose = 10 / 180
        else:
            dis_min_t_pose = 2.5 / 180
        R_Arrive = 0
        c_T, c_T2, c_T3 = 3, 0, -1

        # 算每个follower的目标位置
        cos_dis_pose = (np.trace(self.target_end_mat.T @ self.arm_xmat) - 1) / 2
        if cos_dis_pose > 1.:
            cos_dis_pose = 1.
        elif cos_dis_pose < -1:
            cos_dis_pose = -1

        dis_t_pose = np.acos(cos_dis_pose).reshape([1]) / m.pi

        R_T = np.zeros([1])
        # self.dis_t_old - dis_t > 0
        R_T[(self.dis_t_pose_old - dis_t_pose) > 0] = 100 * (self.dis_t_pose_old - dis_t_pose)[(self.dis_t_pose_old - dis_t_pose) > 0]
        R_T[(self.dis_t_pose_old - dis_t_pose) > 0] = np.clip(R_T[(self.dis_t_pose_old - dis_t_pose) > 0], -1e6, 1)
        # self.dis_t_old - dis_t <= 0, dis_t_ii < delta
        logic2 = (self.dis_t_pose_old - dis_t_pose) <= 0
        R_T[logic2] = -c_T * dis_t_pose[logic2] ** 2 / 2 + c_T3

        # dis_t < dis_min_t
        # R_T[dis_t_pose < dis_min_t_pose] = R_Arrive

        flag_arrive = np.array([False])
        # dis_t < dis_min_t
        flag_arrive[dis_t_pose < dis_min_t_pose] = True

        return R_T, flag_arrive, dis_t_pose

    def get_reward_robot_obs(self):
        delta_o1, delta_o2, delta_o3 = 0.05, 0.2, 0.1
        c_O = 1 / 3

        # 障碍奖励
        dis_obstacle = np.min(self.obs_dis, keepdims=True)
        R_obstacle = np.zeros([1])

        # dis_obstacle < delta_o1
        R_obstacle[dis_obstacle < delta_o1] = -0.5 * (
                1 / (delta_o1 + delta_o3) - 1 / (delta_o2 + delta_o3)) ** 2
        # dis_obstacle < delta_o2
        logic1 = np.logical_and(delta_o1 <= dis_obstacle, dis_obstacle < delta_o2)
        R_obstacle[logic1] = -0.5 * (1 / (dis_obstacle[logic1] + delta_o3) - 1 / (delta_o2 + delta_o3)) ** 2

        R_obstacle *= c_O

        return R_obstacle
