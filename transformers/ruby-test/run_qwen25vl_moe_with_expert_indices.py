import os
import torch
from transformers import AutoConfig

# 检查是否可以导入 Qwen2_5_VLMoEForConditionalGeneration
try:
    from transformers.models.qwen2_5_vl_moe.modeling_qwen2_5_vl_moe import Qwen2_5_VLMoEForConditionalGeneration
    has_qwen2_5_vl_moe = True
except ImportError:
    has_qwen2_5_vl_moe = False
    print("警告: 无法导入 Qwen2_5_VLMoEForConditionalGeneration，请确保已安装相关依赖")

def run_qwen25vl_moe_with_expert_indices(model_path=None):
    """测试使用专家索引的 Qwen2_5_VLMoEForConditionalGeneration 模型"""
    if not has_qwen2_5_vl_moe:
        print("Qwen2_5_VLMoE 不可用，跳过测试")
        return
    
    print("开始测试 Qwen2_5_VLMoEForConditionalGeneration 模型...")
    
    # 设置设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    
    # 加载配置
    config_path = os.path.join(os.path.dirname(__file__), "qwen25vl_moe_config", "config.json")
    print(f"加载配置文件: {config_path}")
    config = AutoConfig.from_pretrained(config_path)
    
    # 创建模型 - 使用 from_pretrained 如果提供了路径
    print("创建模型...")
    if model_path:
        print(f"从 {model_path} 加载预训练模型...")
        model = Qwen2_5_VLMoEForConditionalGeneration.from_pretrained(
            model_path, 
            config=config, 
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32
        )
    else:
        print("从配置创建模型（无预训练权重）...")
        model = Qwen2_5_VLMoEForConditionalGeneration(config)
    
    model.to(device)
    model.eval()
    
    # 创建输入 - 参考测试文件中的格式
    batch_size = 2
    seq_length = 20
    print(f"创建输入: batch_size={batch_size}, seq_length={seq_length}")
    
    # 创建输入 ID
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_length), device=device)
    attention_mask = torch.ones((batch_size, seq_length), device=device)
    
    # 插入图像 token
    num_image_tokens = 4  # 每个样本中的图像 token 数量
    
    # 确保 input_ids 中有图像 token
    input_ids[:, -1] = config.pad_token_id
    
    # 清除可能已存在的特殊 token
    input_ids[input_ids == config.video_token_id] = config.pad_token_id
    input_ids[input_ids == config.image_token_id] = config.pad_token_id
    input_ids[input_ids == config.vision_start_token_id] = config.pad_token_id
    
    # 插入图像 token
    insertion_point = 5
    input_ids[:, insertion_point-1] = config.vision_start_token_id
    input_ids[:, insertion_point] = config.image_token_id
    
    # 创建专家索引 - 第一个样本使用专家0，第二个样本使用专家1
    print("创建专家索引...")
    expert_indices = torch.zeros((batch_size, seq_length), dtype=torch.long, device=device)
    expert_indices[1, :] = 1  # 第二个样本使用专家1
    print(f"专家索引形状: {expert_indices.shape}")
    print(f"专家索引内容:\n{expert_indices}")
    
    # 创建图像输入 - 参考测试文件中的格式
    print("创建图像输入...")
    
    # 创建图像特征
    patch_size = config.vision_config.patch_size
    temporal_patch_size = config.vision_config.temporal_patch_size
    image_size = 224
    num_channels = 3
    
    # 计算每个图像的 patch 数量
    patches_per_image = (image_size // patch_size) ** 2
    
    # 创建像素值
    pixel_values = torch.rand(
        batch_size * patches_per_image,  # 总 patch 数量
        num_channels * (patch_size ** 2) * temporal_patch_size,  # 每个 patch 的特征维度
        device=device
    )
    
    # 创建图像网格信息
    image_grid_thw = torch.tensor([[1, image_size // patch_size, image_size // patch_size]] * batch_size, device=device)
    
    print(f"像素值形状: {pixel_values.shape}")
    print(f"图像网格形状: {image_grid_thw.shape}")
    
    # 前向传播
    print("执行前向传播...")
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            expert_indices=expert_indices,
        )
    
    # 检查输出
    print(f"输出 logits 形状: {outputs.logits.shape}")
    print(f"期望的 logits 形状: {(batch_size, seq_length, config.vocab_size)}")
    
    print("\n测试完成!")
    return outputs

if __name__ == "__main__":
    # 如果有预训练模型路径，可以在这里指定
    model_path = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-basecv/qiuhaibo/workspace/weights/huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct-MoE"  # 例如: "path/to/your/pretrained/model"
    outputs = run_qwen25vl_moe_with_expert_indices(model_path)
