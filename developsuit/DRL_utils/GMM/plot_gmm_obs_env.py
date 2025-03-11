import time
import mujoco.viewer
from dm_control import mjcf
from developsuit.envs.arm7d_env import Arm7d_Env
from developsuit.arenas import *
from developsuit.utils.transform_utils import *
import math as m


# 机械臂末端安装机械抓

class Env_gmm_plot:
    def __init__(self, show_mode="no_show"):
        self.show_mode = show_mode
        # 创建地板
        self._arena = Arena()
        self.mjcf_model = self._arena.mjcf_model

        # 创建机械臂
        self.arm = Arm7d_Env()

        # 放机械臂
        self._arena.attach(self.arm.mjcf_model, quat=mat2quat(rotz(0)))

        self.points = []
        self.spaces = []

        (self.contact, self._viewer, self._timestep, self.physics, self._step_start) \
            = None, None, None, None, None
        self.physics_create()

        self.arm_vel_max_sec = np.ones([self.arm.num_joints]) * 0.1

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
            self._viewer.cam.distance = 1.75
            self._viewer.cam.elevation = -20
            self._viewer.cam.azimuth = 150
            self._viewer.cam.lookat = [0.25, 0.0, 0.4]
            # self._viewer.cam.distance = 1.75
            # self._viewer.cam.elevation = -35
            # self._viewer.cam.azimuth = 30
            # self._viewer.cam.lookat = [0.25, 0.5, 0.5]

        # 控制器
        self.arm.create_controller(self.physics)

    def add_point(self, pos, size, color, alpha, point_type="sphere"):
        pos = pos.reshape([-1, 3])
        # size = size.reshape([-1])
        color = color.reshape([3])

        # mocap
        for ii in range(pos.shape[0]):
            point = self._arena.mjcf_model.worldbody.add("body", mocap=True)
            point.add(
                "geom",
                type=point_type,
                size=size[ii],
                rgba=[color[0], color[1], color[2], alpha],
                conaffinity=0,
                contype=0,
                pos=[pos[ii, 0], pos[ii, 1], pos[ii, 2]],
                quat=[1, 0, 0, 0],
            )
            self.points.append(point)

    def detach_point(self):
        for ii in range(len(self.points)):
            self.points[ii].body.mjcf_model.detach()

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
        self.spaces.append(space)

    # 初始化环境
    def init_env(self):
        # 初始末端位置，距中心0.7的正三角形
        # arm_init = np.array([0., 0., 0., -10.0, 0., 0., 0.]) / 180 * m.pi
        arm_init = np.array([0.0, -70.0, 0.0, -110.0, 0.0, 20.0, 0.0]) / 180 * m.pi

        # 重置物理系统，带入值
        with self.physics.reset_context():
            self.arm.init_env(arm_init)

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

        # 物理系统执行
        self.physics.step()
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
