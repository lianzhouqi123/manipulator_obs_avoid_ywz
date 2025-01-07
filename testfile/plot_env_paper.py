from developsuit.envs.env6d_1 import Env


show_mode = "show"
num_agents = 3
env = Env(num_agents, show_mode=show_mode)

# 初始场景, Fig. 9
env.reset()
env.physics.step()
env.render()
a = 1
