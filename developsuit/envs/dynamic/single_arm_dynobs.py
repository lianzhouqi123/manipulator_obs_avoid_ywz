import time
import mujoco.viewer
from dm_control import mjcf
from ..arm7d_env import Arm7d_Env
from developsuit.arenas import *
from developsuit.utils.transform_utils import *
import math as m


# 机械臂末端安装机械抓

class SingleArmDynObs:
    def __init__(self, show_mode="no_show", obstacle_have=False, obstacle_size_mode="fixed",
                 obstacle_pos_mode="dyn", g=None):
        self.show_mode = show_mode
        self.obstacle_have = obstacle_have
        self.obstacle_size_mode = obstacle_size_mode
        self.obstacle_pos_mode = obstacle_pos_mode
        # 创建地板
        if g is None:
            g = np.array([0, 0, -9.8])
        self._arena = Arena(g=g)
        self.mjcf_model = self._arena.mjcf_model

        # 创建机械臂
        self.arm = Arm7d_Env()

        # 放机械臂
        self._arena.attach(self.arm.mjcf_model, quat=mat2quat(rotz(0)))

        # 障碍物
        if self.obstacle_have:
            if obstacle_pos_mode == "plot":
                self.obstacle_arena = Dyn_Obs_Plot(self._arena, obs_num=15)
            else:
                self.obstacle_arena = Dyn_Obs(self._arena, obs_num=1)

            self.obstacle_arena.reset()
            self.obstacle_arena.obstacle_create()
            # 障碍物距离探测器
            self.obs_dis_sensors = self.add_dis_sensors(geom2=self.obstacle_arena.geoms[0])

        # mocap
        self.mocap_t = self._arena.mjcf_model.worldbody.add("body", name="mocap_t", mocap=True)
        self.mocap_t.add(
            "geom",
            type="sphere",
            size=[0.05],
            rgba=[1, 0, 0, 0.2],
            conaffinity=0,
            contype=0,
            pos=[0.0, 0.0, 0.0],  # -0.5, -0.7d + 0.4 * np.random.random(), 0.6d
            quat=[1, 0, 0, 0],
        )

        # 初始化physics
        (self.contact, self._viewer, self._timestep, self.physics, self._step_start,
         self.cnt_permit_id) \
            = None, None, None, None, None, None
        self.physics_create()

        self.obs_freeze_step = 0
        self.obs_ini_vel = np.zeros([3])
        self.i_step = 0

        # 在子环境中会被修改的参数
        self.arm_vel_max_sec = np.ones([self.arm.num_joints]) * 0.1
        self.obs_freeze_step_max = 500  # 在子环境中修改
        self.rdm_vel_range = np.array([[0., 0.], [-1., 1.], [-0., 0.]])

    def physics_create(self):
        # 关闭老的物理模型
        if self._viewer is not None:
            if self._viewer.is_running():
                self._viewer.close()
        if self.physics is not None:
            del self.physics
        # 生成物理模型
        self.physics = mjcf.Physics.from_mjcf_model(self._arena.mjcf_model)
        self.physics.data.time = 0.01
        self._timestep = self.physics.model.opt.timestep
        self.contact = self.physics.data.contact
        if self.show_mode == "show":
            self._viewer = mujoco.viewer.launch_passive(self.physics.model.ptr, self.physics.data.ptr)
            # self._viewer.cam.distance = 2.75
            # self._viewer.cam.elevation = -35
            # self._viewer.cam.lookat = [0.25, 0.5, 0]
            self._viewer.cam.distance = 1.75
            self._viewer.cam.elevation = -25
            self._viewer.cam.azimuth = 60
            self._viewer.cam.lookat = [0.25, 0.0, 0.4]

            self._viewer.cam.distance = 2.25
            self._viewer.cam.elevation = -35
            self._viewer.cam.azimuth = 50
            self._viewer.cam.lookat = [0.45, 0.0, 0.9]

        # 控制器
        self.arm.create_controller(self.physics)

        # 允许碰撞对
        self.cnt_permit_id = np.array([[self.ground_geom_id[0], obstacle_id]
                                       for obstacle_id in self.obstacles_id]).reshape([-1, 2])

    # 初始化环境
    def init_env(self, obs_pos=None, obs_size=None, obs_freeze_step=None, obs_ini_vel=None):
        # 初始末端位置，距中心0.7的正三角形
        # arm_init = np.array([0., 0., 0., -10.0, 0., 0., 0.]) / 180 * m.pi
        arm_init = np.array([0.0, -70.0, 0.0, -110.0, 0.0, 20.0, 0.0]) / 180 * m.pi
        self.i_step = 0

        # 更改障碍物尺寸
        if self.obstacle_have:
            self.obstacle_arena.reset(obs_size)
            self.obstacle_arena.obstacle_create(obs_size)

            # 障碍物距离探测器
            self.change_dis_sensors(self.obstacle_arena.geoms[0])

        self.physics_create()
        if self.obstacle_have:
            if self.obstacle_pos_mode == "dyn" or self.obstacle_pos_mode == "plot":
                if obs_freeze_step is None:
                    self.obs_freeze_step = np.random.random_integers(0, self.obs_freeze_step_max)
                else:
                    self.obs_freeze_step = int(obs_freeze_step)

                # 单障碍物模式，注意vel要[-1, 3]
                if obs_ini_vel is None:
                    # x轴不加速度
                    vel_y = np.random.uniform(low=self.rdm_vel_range[1, 0], high=self.rdm_vel_range[1, 1])
                    vel_z = np.random.uniform(low=self.rdm_vel_range[2, 0], high=self.rdm_vel_range[2, 1])
                    vel = np.array([0, vel_y, vel_z])
                    self.obs_ini_vel = vel.reshape([-1, 3])
                else:
                    self.obs_ini_vel = obs_ini_vel.reshape([-1, 3])

            elif self.obstacle_pos_mode == "fixed":
                self.obs_freeze_step = int(1e5)
                self.obs_ini_vel = np.zeros([1, 3])  # 单障碍物模式
                if obs_ini_vel is not None or obs_freeze_step is not None:
                    print("当前模式为固定障碍，obs_ini_vel和obs_freeze_step将失效")
            else:
                raise "不支持的obstacle_pos_mode"


        # 重置物理系统，带入值
        with self.physics.reset_context():
            self.arm.init_env(arm_init)
            if self.obstacle_have:
                self.obstacle_arena.obstacle_set_pos(self.physics, obs_pos)
            self.obs_ini_pos = self.obstacle_pos.copy()

        # 显示
        self.render()
        pass

    def robots_ctrl(self, joints=None, joint_steps=None):
        joint, joint_step = None, None
        if joints is not None:
            joint = joints.reshape([-1])
        if joint_steps is not None:
            joint_step = joint_steps.reshape([-1])
        self.arm.ctrl(joint_arm=joint, joint_arm_step=joint_step, max_arm_sec=self.arm_vel_max_sec)

    # 总控，执行物理模型
    def physics_step(self):
        self.arm.step()
        if self.obstacle_have:
            if self.obs_freeze_step is not None:
                if self.i_step < self.obs_freeze_step:
                    self.obstacle_arena.freeze_obs(self.physics)
                    self.obstacle_arena.obstacle_set_pos(self.physics, self.obs_ini_pos)
                elif self.i_step == self.obs_freeze_step:
                    self.obstacle_arena.obstacle_set_vel(self.physics, self.obs_ini_vel)

        # 物理系统执行
        self.physics.step()
        self.i_step += 1
        # 显示
        self.render()

    def render(self):
        if self.show_mode == "show":
            # 可视化
            self._step_start = time.time()
            self._viewer.sync()
            time_until_next_step = self._timestep - (time.time() - self._step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

    def add_dis_sensors(self, body2=None, geom2=None):
        # 添加传感器
        sensors = []
        for ii in range(len(self.arm.geoms)):
            geom = self.arm.geoms[ii]  # mesh物体

            # 添加fromto传感器
            sensor = self.mjcf_model.sensor.add(element_name="distance", geom1=geom, body2=body2, geom2=geom2,
                                                cutoff="2.0")
            sensors.append(sensor)

        return sensors

    def change_dis_sensors(self, geom2):
        for ii in range(len(self.mjcf_model.sensor.distance)):
            self.mjcf_model.sensor.distance[ii].geom2 = geom2

    def get_dis_sensors(self, sensors):
        data = np.array(self.physics.bind(sensors).sensordata)

        return data

    @property
    def arm_qpos(self):
        return self.arm.qpos.reshape([-1, self.arm.num_joints])

    @property
    def arm_qvel(self):
        return self.arm.qvel.reshape([-1, self.arm.num_joints])

    @property
    def arm_xpos(self):
        return self.arm.xpos.reshape([-1, 3])

    @property
    def arm_xmat(self):
        return self.arm.xmat.reshape([3, 3])

    # 障碍物位置
    @property
    def obstacle_pos(self):
        return self.obstacle_arena.pos(self.physics).reshape([-1, 3])

    @property
    def obstacle_vel(self):
        return self.obstacle_arena.vel(self.physics).reshape([-1, 3])

    # 障碍物尺寸
    @property
    def obstacle_size(self):
        return np.array(self.obstacle_arena.obs_sizes)

    @property
    def obs_dis(self):
        return self.get_dis_sensors(self.obs_dis_sensors)

    # 大地geom编号
    @property
    def ground_geom_id(self):
        return np.array([self.physics.bind(self._arena.ground_geom).element_id]).reshape([-1])

    # 障碍物编号
    @property
    def obstacles_id(self):
        if self.obstacle_have:
            obstacle_id = np.hstack([self.physics.bind(self.obstacle_arena.obstacles[ii].geom).element_id
                                    for ii in range(self.obstacle_arena.obs_num)]).reshape([-1])
        else:
            obstacle_id = np.array([-1])
        return obstacle_id

    @property
    def cnt_id(self):
        cnt_id = []
        cnt_id_all = np.array(self.contact.geom).reshape([-1, 2])
        for row in cnt_id_all:
            # 判断每一行是否出现在允许的接触中
            if not np.any(np.all(self.cnt_permit_id == row, axis=1)):
                cnt_id.append(row)

        cnt_id = np.array(cnt_id).reshape([-1, 2])

        return cnt_id

    @property
    def is_cnt_obs_ground(self):
        cnt_id_obs_ground = np.array([[self.ground_geom_id[0], obstacle_id]
                  for obstacle_id in self.obstacles_id]).reshape([-1, 2])  # 所有障碍物与地面的接触编号对
        cnt_id_all = np.array(self.contact.geom).reshape([-1, 2])  # 所有实际接触的编号对
        cnt = False
        for row in cnt_id_all:
            # 判断每一行是否出现障碍物与地面的接触
            if np.any(np.all(cnt_id_obs_ground == row, axis=1)):
                cnt = True
                break

        return cnt
