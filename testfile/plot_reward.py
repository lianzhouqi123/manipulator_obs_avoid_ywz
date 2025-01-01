import pandas as pd
import matplotlib.pyplot as plt
from developsuit.utils.plot_utils import average_every_n


load_file = "../result/14/1419-thrd-flex/"

# df = pd.read_csv('{}/reward_pl_global.csv'.format(load_file), header=None)
df = pd.read_csv('{}/reward_pl_robot.csv'.format(load_file), header=None)
plot_list = df.values.reshape(-1)

# episodes_list = list(range(len(plot_list)))
# plt.plot(episodes_list, plot_list)
# plt.xlabel('Episodes')
# plt.ylabel('Rewards')
# plt.show()

fig = plt.figure()
plot_list = [x for x in plot_list if abs(x) <= 1e4]
plot_list = average_every_n(plot_list, 10, keep_len=True)
episodes_list = list(range(len(plot_list)))
plt.plot(episodes_list, plot_list)
fig_name = "value"
plt.xlabel("Episodes")
plt.ylabel(fig_name)
plt.show()
