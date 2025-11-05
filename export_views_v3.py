import os
import torch
from pathlib import Path
import imageio.v2 as imageio
import torch.serialization

# 允许 OpenMP 重复加载，防止崩溃
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ====== 配置区：根据你的训练结果来填 ======
RUN_DIR = Path("outputs/processed/nerfacto/2025-10-29_154943")
CKPT_DIR = RUN_DIR / "nerfstudio_models"

# 这里一定要和你的 ckpt 文件名一模一样
LAST_CKPT = "step-000002999.ckpt"

CKPT_PATH = CKPT_DIR / LAST_CKPT

OUTPUT_DIR = Path("renders/stills_manual")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(">>> 使用的 checkpoint:", CKPT_PATH)

# 覆盖 torch.load 安全限制：允许完整反序列化
_orig_load = torch.load
def trusted_load(f, map_location=None):
    return _orig_load(f, map_location=map_location, weights_only=False)
torch.load = trusted_load

# 1. 读取 checkpoint
print(">>> 正在读取 checkpoint ...")
ckpt = torch.load(CKPT_PATH, map_location="cpu")

# 一些版本把 pipeline 放在 ckpt["pipeline"]
pipeline = ckpt.get("pipeline", None)

# 有些版本会嵌套在 ckpt["state"]["pipeline"]
if pipeline is None and "state" in ckpt and isinstance(ckpt["state"], dict):
    pipeline = ckpt["state"].get("pipeline", None)

if pipeline is None:
    print(">>> checkpoint 内的 keys:", ckpt.keys())
    raise RuntimeError("无法在 checkpoint 里找到 pipeline 对象，请把上面这行 keys 信息截图给我")

step = ckpt.get("step", ckpt.get("global_step", "UNKNOWN"))
print(">>> checkpoint step:", step)

# 切换 eval 模式（不训练，只推理）
pipeline.eval()
pipeline.model.eval()

# 2. 找到可以用的 dataset (eval_dataset 或 train_dataset)
datamanager = pipeline.datamanager

eval_dataset = getattr(datamanager, "eval_dataset", None)
if eval_dataset is None and hasattr(datamanager, "get_eval_dataset"):
    eval_dataset = datamanager.get_eval_dataset()

if eval_dataset is None:
    print(">>> 警告：没有 eval_dataset，使用 train_dataset")
    eval_dataset = getattr(datamanager, "train_dataset", None)

if eval_dataset is None:
    raise RuntimeError("datamanager 里没有可用的数据集")

# 3. 渲染前10个视角
from nerfstudio.utils.eval_utils import render_image

print(">>> 开始渲染前10个视角到 PNG ...")
num_views = min(10, len(eval_dataset))
for i in range(num_views):
    sample = eval_dataset[i]

    # 有的版本需要 datamanager.collate() 把单个样本打包成 batch
    if hasattr(datamanager, "collate"):
        batch = datamanager.collate([sample])
    else:
        batch = sample

    with torch.no_grad():
        out = render_image(pipeline.model, batch)
        rgb = out["rgb"].clamp(0.0, 1.0).cpu().numpy()

    out_path = OUTPUT_DIR / f"frame_{i:03d}.png"
    imageio.imwrite(out_path, (rgb * 255).astype("uint8"))
    print(f"✅ 已保存 {out_path}")

print(">>> 完成！请查看文件夹:", OUTPUT_DIR)

