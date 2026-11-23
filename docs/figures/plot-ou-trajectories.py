import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
out = Path(__file__).parent
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams.update({'font.size': 16, 'text.usetex': True})
rng = np.random.default_rng(20261123)
tau = 20.0
dt = 0.1
t = np.arange(0, 200.0 + dt/2, dt)
a = np.exp(-dt/tau)
x = np.empty((4, len(t)))
x[:, 0] = rng.normal(size=4)
for i in range(1, len(t)):
    x[:, i] = a*x[:, i-1] + np.sqrt(1-a*a)*rng.normal(size=4)
fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True, sharey=True, constrained_layout=True)
colors = ['#2468a2', '#dc7a33', '#38876f', '#9b5d9f']
for i, (ax, color) in enumerate(zip(axes, colors), 1):
    ax.plot(t, x[i-1], lw=1.35, color=color)
    ax.axhline(0, color='0.65', lw=0.7)
    ax.set_ylabel(r'$x_{%d}(t)$' % i)
    ax.set_ylim(-3.7, 3.7)
    ax.set_yticks([-2, 0, 2])
    ax.spines[['top', 'right']].set_visible(False)
axes[0].set_title(r'Stationary OU noise: four independent trajectories, $\tau_c=20\,\mathrm{ns}$')
axes[-1].set_xlabel(r'Time $t$ (ns)')
fig.savefig(out/'ou-trajectories.png', dpi=200, facecolor='white')
fig.savefig(out/'ou-trajectories.pdf', facecolor='white')
