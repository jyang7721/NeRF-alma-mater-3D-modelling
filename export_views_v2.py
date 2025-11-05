import os
import torch
from pathlib import Path

# 路径配置：你的训练输出目录
RUN_DIR = Path("outputs/processed/nerfacto/2025-10-29_154943")
CONFIG_PATH = RUN_DIR / "config.yml"

OUTPUT_DIR = Path("renders/stills_manual")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(">>> 使用的训练结果目录:", RUN_DIR)
print(">>> 使用的配置文件:", CONFIG_PATH)

# 解决 OpenMP 多副本崩溃的问题（如果这行报错可以忽略）
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 覆盖 torch.load 的安全限制：强制允许完全反序列化
import torch.serialization
_orig_load = torch.load
def trusted_load(f, map_location=None):
    return _orig_load(f, map_location=map_location, weights_only=False)
torch.load = trusted_load

############################################
# 1. 载入 config，并构建 pipeline
############################################

import yaml
from nerfstudio.engine.trainer import TrainerConfig

print(">>> 读取 config.yml ...")
with open(CONFIG_PATH, "r") as f:
    config_dict = yaml.safe_load(f)

# 把字典还原成 TrainerConfig
try:
    trainer_config = TrainerConfig.construct(**config_dict)
except AttributeError:
    # 有些版本没有 construct，用直接初始化
    trainer_config = TrainerConfig(**config_dict)

print(">>> 构建 pipeline (CPU 推理模式)...")
trainer_config.machine.device_type = "cpu"
trainer_config.pipeline.model.implementation = "torch"

pipeline = trainer_config.pipeline.setup()
pipeline.model.eval()

############################################
# 2. 拿到 eval / train 视角
############################################

datamanager = pipeline.datamanager

eval_dataset = getattr(datamanager, "eval_dataset", None)
if eval_dataset is None and hasattr(datamanager, "get_eval_dataset"):
    eval_dataset = datamanager.get_eval_dataset()

if eval_dataset is None:
    print(">>> 没有eval集，使用训练集视角")
    eval_dataset = getattr(datamanager, "train_dataset", None)

if eval_dataset is None:
    raise RuntimeError("无法找到可用的数据集来渲染视角。")

############################################
# 3. 渲染前10个视角
############################################

from nerfstudio.utils.eval_utils import render_image

print(">>> 开始渲染前10个视角到 PNG...")
for i in range(min(10, len(eval_dataset))):
    sample = eval_dataset[i]

    # 有的版本 datamanager 需要把单个样本 collate 成 batch
    if hasattr(datamanager, "collate"):
        batch = datamanager.collate([sample])
    else:
        batch = sample

    with torch.no_grad():
        out = render_image(pipeline.model, batch)
        rgb = out["rgb"].clamp(0.0, 1.0).cpu().numpy()

    import imageio.v2 as imageio
    out_path = OUTPUT_DIR / f"frame_{i:03d}.png"
    imageio.imwrite(out_path, (rgb * 255).astype("uint8"))
    print(f"✅ 已保存 {out_path}")

print(">>> 全部完成！请查看文件夹:", OUTPUT_DIR)

