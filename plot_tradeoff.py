import matplotlib.pyplot as plt
import pandas as pd

t = pd.read_csv('results/tradeoff.csv')
m = pd.read_csv('results/metrics.csv')

fig, axes = plt.subplots(1, t.cutoff.nunique(), figsize=(12, 4), sharey=True)
for ax, (cutoff, g) in zip(axes, t.groupby('cutoff')):
    ax.plot(g.coverage, g.recall, 'o-', label='itemknn + penalty')
    for _, r in g.iterrows():
        ax.annotate(f"b={r.pop_penalty}", (r.coverage, r.recall), fontsize=8)
    mm = m[m.cutoff == cutoff]
    for _, r in mm.iterrows():
        if r.model != 'itemknn':
            ax.plot(r.coverage, r.recall, 's', label=r.model)
    ax.set_title(cutoff)
    ax.set_xlabel('coverage')
axes[0].set_ylabel('recall@10')
axes[0].legend()
plt.savefig('results/tradeoff.png')
# plt.show()
