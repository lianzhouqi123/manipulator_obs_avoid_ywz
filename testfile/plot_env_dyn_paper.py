from developsuit.envs.dynamic.env_gmm_dyn_1_2_plotenv import Env


show_mode = "show"
env = Env(show_mode=show_mode)

# 初始场景, Fig. 9
env.reset()
env.physics.step()
env.render()
a = 1
