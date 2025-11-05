import os
import torch
from pathlib import Path
import imageio.v2 as imageio
import torch.serialization

# 防止 OpenMP 崩
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 允许 torch.load 完整反序列化
_orig_load = torch.load
def trusted_load(f, map_location=None):
    return _orig_load(f, map_location=map_location, weights_only=False)
torch.load = trusted_load

########################################
# 路径配置
########################################
DATA_DIR = Path("my_scene/processed")  # 你 ns-process-data 生成的数据
RUN_DIR = Path("outputs/processed/nerfacto/2025-10-29_154943")
CKPT_DIR = RUN_DIR / "nerfstudio_models"
CKPT_PATH = CKPT_DIR / "step-000002999.ckpt"  # 改成你的 ckpt 文件名

OUTPUT_DIR = Path("renders/stills_manual")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(">>> 使用数据目录:", DATA_DIR)
print(">>> 使用 checkpoint:", CKPT_PATH)

########################################
# 0. 读取 checkpoint
########################################
ckpt = torch.load(CKPT_PATH, map_location="cpu")
print(">>> ckpt keys:", ckpt.keys())

pipeline_state = ckpt["pipeline"]
print(">>> pipeline_state 前几个key:", list(pipeline_state.keys())[:8])

########################################
# 1. 构建完整 pipeline (带 datamanager + model)
#    这里我们给每个Config提供正确的 _target 类
########################################

from nerfstudio.data.datamanagers.parallel_datamanager import ParallelDataManagerConfig, ParallelDataManager
from nerfstudio.data.dataparsers.nerfstudio_dataparser import NerfstudioDataParserConfig
from nerfstudio.models.nerfacto import NerfactoModelConfig, NerfactoModel
from nerfstudio.pipelines.base_pipeline import VanillaPipelineConfig, VanillaPipeline
from nerfstudio.configs.base_config import MachineConfig
from nerfstudio.data.pixel_samplers import PixelSamplerConfig

print(">>> 搭建推理配置...")

machine_cfg = MachineConfig(
    seed=42,
    num_devices=1,
    num_machines=1,
    machine_rank=0,
    dist_url="auto",
    device_type="cpu",
)

datamanager_cfg = ParallelDataManagerConfig(
    _target=ParallelDataManager,
    data=DATA_DIR,
    dataparser=NerfstudioDataParserConfig(
        _target=None,  # NerfstudioDataParserConfig里已经内置 _target 信息，留None可以
        data=Path("."),           # 相对 processed 目录
        scale_factor=1.0,
        scene_scale=1.0,
        orientation_method="up",
        center_method="poses",
        auto_scale_poses=True,
        eval_mode="fraction",
        train_split_fraction=0.9,
        eval_interval=8,
    ),
    train_num_rays_per_batch=1024,
    eval_num_rays_per_batch=1024,
    pixel_sampler=PixelSamplerConfig(
        _target=None,
        num_rays_per_batch=1024,
        keep_full_image=False,
        is_equirectangular=False,
        rejection_sample_mask=True,
    ),
    num_processes=1,
    queue_size=2,
)

model_cfg = NerfactoModelConfig(
    _target=NerfactoModel,
    implementation="torch",     # CPU friendly
    eval_num_rays_per_chunk=8192,
    hidden_dim=64,
    hidden_dim_color=64,
    near_plane=0.05,
    far_plane=1000.0,
    background_color="last_sample",
)

pipeline_cfg = VanillaPipelineConfig(
    _target=VanillaPipeline,
    datamanager=datamanager_cfg,
    model=model_cfg,
)

print(">>> 根据 config 实例化 pipeline ...")
pipeline = pipeline_cfg.setup(device=torch.device("cpu"))
model = pipeline.model
datamanager = pipeline.datamanager

model.eval()

########################################
# 2. 把 checkpoint 的权重塞进 model
#
#    我们观察到 checkpoint 的key像:
#    '_model.field.mlp_base.model.0.hash_table'
#    所以我们去掉开头的 '_model.' 然后和 model.state_dict() 对齐
########################################

model_state_to_load = {}
for k, v in pipeline_state.items():
    if k.startswith("_model."):
        new_k = k[len("_model."):]  # 去掉前缀 "_model."
        model_state_to_load[new_k] = v

print(">>> 将要加载到 model 的参数数量:", len(model_state_to_load))

missing, unexpected = model.load_state_dict(model_state_to_load, strict=False)
print(">>> 加载权重完成")
print(">>> missing keys =", missing)
print(">>> unexpected keys =", unexpected)

########################################
# 3. 取相机视角并渲染
########################################

from nerfstudio.utils.eval_utils import render_image

# datamanager 通常有 eval_dataset/train_dataset
eval_dataset = getattr(datamanager, "eval_dataset", None)
if eval_dataset is None and hasattr(datamanager, "get_eval_dataset"):
    eval_dataset = datamanager.get_eval_dataset()
if eval_dataset is None:
    print(">>> 没有 eval_dataset，用 train_dataset")
    eval_dataset = getattr(datamanager, "train_dataset", None)
if eval_dataset is None:
    raise RuntimeError("无法从 datamanager 拿到 dataset，渲染中止。")

print(">>> 开始渲染前3个视角到 PNG ... (CPU会慢一点)")

num_views = min(3, len(eval_dataset))
for i in range(num_views):
    sample = eval_dataset[i]

    # 某些版本需要 datamanager.collate() -> batch
    if hasattr(datamanager, "collate"):
        batch = datamanager.collate([sample])
    else:
        batch = sample

    with torch.no_grad():
        out = render_image(model, batch)
        rgb = out["rgb"].clamp(0.0, 1.0).cpu().numpy()

    out_path = OUTPUT_DIR / f"final_frame_{i:03d}.png"
    imageio.imwrite(out_path, (rgb * 255).astype("uint8"))
    print(f"✅ 已保存 {out_path}")

print(">>> 全部完成！请查看:", OUTPUT_DIR)

