import os
import torch
from pathlib import Path

# === 配置：这里是你训练好的模型路径 ===
RUN_DIR = Path("outputs/processed/nerfacto/2025-10-29_154943")
OUTPUT_DIR = Path("renders/stills_manual")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# === 导入 nerfstudio 内部模块 ===
from nerfstudio.configs.base_config import load_config
from nerfstudio.utils.eval_utils import eval_load_checkpoint, get_eval_dataloader, render_image

# === 绕过 torch.load 的安全限制 ===
import torch.serialization
_orig_load = torch.load
def trusted_load(f, map_location=None):
    return _orig_load(f, map_location=map_location, weights_only=False)
torch.load = trusted_load

print(">>> 正在加载配置文件...")
config_path = RUN_DIR / "config.yml"
config = load_config(config_path)

# === 构建模型和数据管线 ===
print(">>> 初始化管线（使用CPU）...")
config.machine.device_type = "cpu"
config.pipeline.model.implementation = "torch"
pipeline, checkpoint_path, step = eval_load_checkpoint(config, pipeline=None, step=None, eval_mode=True)
pipeline.eval()

print(">>> 模型加载完成，检查点：", checkpoint_path)
print(">>> 当前训练步数：", step)

# === 获取验证集视角 ===
print(">>> 创建数据加载器...")
dataloader = get_eval_dataloader(config, pipeline)

# === 渲染输出 ===
print(">>> 开始渲染...")
for i, batch in enumerate(dataloader):
    with torch.no_grad():
        render_out = render_image(pipeline.model, batch)
        rgb = render_out["rgb"].clamp(0.0, 1.0).cpu().numpy()

    import imageio.v2 as imageio
    out_path = OUTPUT_DIR / f"frame_{i:03d}.png"
    imageio.imwrite(out_path, (rgb * 255).astype("uint8"))
    print(f"✅ 已保存 {out_path}")

    if i >= 9:
        break  # 只渲染前10张以节省时间

print(">>> 渲染完成！请查看文件夹：", OUTPUT_DIR)


