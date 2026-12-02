from developsuit.utils.transform_utils import *
from developsuit.utils.dis_polygon import *
from .single_arm_dynobs import SingleArmDynObs


def calculate_trajectory(obs_pos0, obs_vel0, g, time_interval, num_points):
    """
    计算物体在重力场中的运动轨迹位置序列

    参数:
        obs_pos0: numpy数组，形状为[3]，初始位置 (x0, y0, z0)
        obs_vel0: numpy数组，形状为[3]，初始速度 (vx0, vy0, vz0)
        g: 重力加速度大小（取正值，默认沿z轴负方向）
        time_interval: 时间间隔（相邻两个位置的时间差）
        num_points: 输出位置的数量

    返回:
        trajectory: numpy数组，形状为[num_points, 3]，每一行表示对应时刻的位置
    """
    # 定义加速度向量（重力沿z轴负方向）
    acceleration = g

    # 生成时间序列（从0开始，共num_points个点，间隔为time_interval）
    time_points = np.arange(0, num_points * time_interval, time_interval)

    # 利用运动学公式计算每个时刻的位置：r(t) = r0 + v0*t + 0.5*a*t²
    # 通过广播机制实现批量计算（time_points扩展为[num_points, 1]以匹配位置维度）
    trajectory = obs_pos0 + \
                 obs_vel0 * time_points[:, np.newaxis] + \
                 0.5 * acceleration * time_points[:, np.newaxis] ** 2

    return trajectory


class Env(SingleArmDynObs):
    def __init__(self, show_mode="no_show"):
        g = np.array([0, 0, -9.8])
        self.g = g
        # g = np.array([0, 0, -1.6])
        super().__init__(show_mode=show_mode, obstacle_have=True, obstacle_size_mode="random",
                         obstacle_pos_mode="plot", g=g)
        self.easy_state_count = None
        self.difficult_state_count = None
        self.target_end = None
        self.dis_t_old = None

        self.obs_dim_robot = 23
        self.action_dim_robot = 7
        self.obs_critic_dim = self.obs_dim_robot
        self.arm_vel_max_step = np.array([0.01] * self.arm.num_joints)
        self.action_max = self.arm_vel_max_step
        self.env_create_info_size = 9

        # self.max_obs_dis = 1.5  # 相对于基座
        self.target_range = np.array([[0.3, 0.55], [-0.3, 0.3], [0.1, 0.2]])
        self.goal_space = np.array([[0.3, 0.55], [-0.3, 0.3], [0.1, 0.2]])

        self.rdm_pos_range = np.array([[0.2, 0.45],
                                       [-0.4, 0.4],
                                       [1.50, 1.6], ]) #  随机初始化的范围
        self.norm_pos_range = np.array([[0.2, 0.45], [-0.8, 0.8], [0., 2.]])  # 过程中归一化的范围
        self.rdm_size_range = np.array([[0.03, 0.03], ])
        self.obstacle_arena.set_property(rdm_pos_range=self.rdm_pos_range, rdm_size_range=self.rdm_size_range)

        self.obs_freeze_step_max = 50
        self.rdm_vel_range = np.array([[0., 0.], [-1., 1.], [-1., 1.]]) #  随机初始化的范围
        self.norm_vel_range = np.array([[-1., 1.], [-1., 1.], [-6., 1.]])  # 过程中归一化的范围

        self.add_space(self.goal_space, color=np.array([0.0, 0.0, 0.5]), alpha=0.1)
        self.add_space(self.rdm_pos_range, color=np.array([0.0, 0.5, 0.0]), alpha=0.1)


    def reset(self):
        target_end = np.array([0.35, 0., 0.15])
        obs_velyz = np.array([-0.8, -0.2])
        obs_pos0 = np.array([0.25, 0.35, 1.55])
        obs_freeze_step = 0.

        # 初始速度加上x轴
        obs_ini_vel = np.hstack((np.zeros([1]), obs_velyz.reshape([-1]))).reshape([1, 3])

        # 计算路径
        trajectory = calculate_trajectory(obs_pos0, obs_ini_vel, self.g, 0.05, self.obstacle_arena.obs_num)
        obs_pos = trajectory.reshape([self.obstacle_arena.obs_num, 3])
        obs_size = np.repeat(self.rdm_size_range[0, 0], self.obstacle_arena.obs_num).reshape([self.obstacle_arena.obs_num, 1])

        # 初始化环境
        super().init_env(obs_pos=obs_pos, obs_size=obs_size,
                         obs_freeze_step=obs_freeze_step, obs_ini_vel=obs_ini_vel)

        self.target_end = target_end.reshape([-1])

        self.physics.bind(self.mocap_t).mocap_pos[:] = (
            np.array([self.target_end[0], self.target_end[1], self.target_end[2]]))

        target_ref_end = self.target_end - self.arm_xpos
        self.dis_t_old = np.linalg.norm(target_ref_end, axis=1)

    def step(self, action):

        return None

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
