import torch, glob, os
from checkpoint import read_checkpoint
from collections import OrderedDict

# Grab latest checkpoint file
src = sorted(
    [p for p in glob.glob("models/checkpoint_*.pth") if not p.endswith("_renamed.pth")],
    key=lambda p: int(p.split("_")[-1].split(".")[0]),
    reverse=True,
)[0]
dst = src.replace(".pth", "_renamed.pth")

ckpt = read_checkpoint(src)
old_state = ckpt["model_state_dict"]
new_state = OrderedDict()

# rename keys
for k, v in old_state.items():
    k2 = k.replace("row_clue_transformer", "row_trans") \
          .replace("col_clue_transformer", "col_trans")
    new_state[k2] = v

ckpt["model_state_dict"] = new_state
for name in ("reward_list", "correct_guess_percent_list"):
    ckpt[name] = list(map(float, ckpt[name]))
torch.save(ckpt, dst)
print(f"✔ wrote {dst}")
