import numpy as np
import math as m

angle = 2 * np.arange(180) / 180 * m.pi

for ii in range(len(angle)):
    x = m.cos(angle[ii])
    y = m.sin(angle[ii])
    print("""<site name="radars""" + str(ii) + """\" pos="0.0 0 0.03" zaxis=\""""+ str(x) + " " + str(y) + """ 0"/>""")
    # print("""<rangefinder site="radars""" + str(ii) + """\"/>""")