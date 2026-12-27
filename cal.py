import torch
import torch.nn as nn
from options.train_options import TrainOptions
from options.test_options import TestOptions
from data import CreateDataLoader
from models import create_model
from util.visualizer import Visualizer
def estimate_model_memory_train(model, sample_data, dtype=torch.float32, device='cuda'):
    """
    粗略估算训练模式下 Pix2Pix / GAN 模型显存
    Args:
        model: 已经创建好的模型实例，需包含 G 和 D
        sample_data: 数据字典，和 model.set_input() 接口兼容
        dtype: float32 或 float16
        device: cuda 或 cpu
    Returns:
        dict: 各部分显存占用（MB）
    """
    bytes_per_element = 4 if dtype==torch.float32 else 2

    model.to(device)
    model.eval()  # 用 eval 模式进行显存估算，不需要梯度

    # 先把数据也放到 device
    for k in sample_data:
        if isinstance(sample_data[k], torch.Tensor):
            sample_data[k] = sample_data[k].to(device)

    # -----------------------------
    # 1. 参数显存
    param_size_G = sum(p.numel() for p in model.netG.parameters()) * bytes_per_element / 1024**2
    param_size_D = sum(p.numel() for p in getattr(model, 'netD', nn.Module()).parameters()) * bytes_per_element / 1024**2
    total_param = param_size_G + param_size_D

    # 2. 优化器状态显存 (假设 Adam)
    optimizer_size = total_param * 3  # 保存梯度和一阶二阶动量

    # -----------------------------
    # 3. 前向激活显存
    activation_size = 0
    hooks = []

    def hook(module, input, output):
        nonlocal activation_size
        if isinstance(output, torch.Tensor):
            activation_size += output.numel() * bytes_per_element / 1024**2
        elif isinstance(output, (list, tuple)):
            for o in output:
                if isinstance(o, torch.Tensor):
                    activation_size += o.numel() * bytes_per_element / 1024**2

    for layer in model.modules():
        if not isinstance(layer, nn.Sequential) and not isinstance(layer, nn.ModuleList) and layer != model:
            hooks.append(layer.register_forward_hook(hook))

    # 使用 sample_data 进行一次前向
    with torch.no_grad():
        model.set_input(sample_data)
        model.forward()  # 只计算生成器前向，如果想算判别器也可以调用 backward_D 模拟

    for h in hooks:
        h.remove()

    total_memory = total_param + optimizer_size + activation_size

    return {
        "Param Memory (MB)": total_param,
        "Optimizer Memory (MB)": optimizer_size,
        "Activation Memory (MB)": activation_size,
        "Total Estimated Memory (MB)": total_memory
    }


# =========================
# 使用示例
# =========================
if __name__ == "__main__":
    # 假设你的 model 已经创建好了，比如：
    opt = TrainOptions().parse()
    model = create_model(opt)
    model.setup(opt)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)

    # 构造一个 sample_data 与 set_input 兼容
    # 假设输入是 batch_size=1，单通道红外图像 256x256
    sample_data = {
        'A': torch.randn(1, 1, 256, 256),
        'B': torch.randn(1, 3, 256, 256),
        'A_paths': ['dummy'],
        'B_paths': ['dummy']
    }

    mem_usage = estimate_model_memory_train(model, sample_data, dtype=torch.float32, device=device)
    print(mem_usage)
