# %%
import json
import matplotlib.pyplot as plt

d = json.load(open("results/run0/log.json"))["log"]
steps = [r["step"] for r in d]

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(steps, [r["train_acc"] for r in d], label="train")
ax[0].plot(steps, [r["val_acc"] for r in d], label="val")
ax[0].set(xlabel="step", ylabel="accuracy", title="Grokking"); ax[0].legend()

ax[1].plot(steps, [r["train_loss"] for r in d], label="train")
ax[1].plot(steps, [r["val_loss"] for r in d], label="val")
ax[1].set(xlabel="step", ylabel="loss", yscale="log"); ax[1].legend()

plt.savefig("results/figures/grokking_run0.png", dpi=150, bbox_inches="tight")
plt.show()