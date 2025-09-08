import torch
from transformers import AutoModelForCausalLM, AutoConfig, Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl_moe.modeling_qwen2_5_vl_moe import Qwen2_5_VLMoEForConditionalGeneration
from transformers.models.qwen2_5_vl_moe.configuration_qwen2_5_vl_moe import Qwen2_5_VLMoEConfig
import os
import re

def copy_dense_weights_to_moe(dense_model_path, moe_config_path, output_path):
    """
    将 Dense 模型的权重复制到 MoE 模型中
    
    Args:
        dense_model_path: Dense 模型路径
        moe_config_path: MoE 模型配置文件路径
        output_path: 输出 MoE 模型的路径
    """
    print(f"加载 Dense 模型: {dense_model_path}")
    dense_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(dense_model_path, trust_remote_code=True)
    
    print(f"加载 MoE 配置: {moe_config_path}")
    moe_config = Qwen2_5_VLMoEConfig.from_pretrained(moe_config_path, trust_remote_code=True)
    
    print("创建 MoE 模型")
    moe_model = Qwen2_5_VLMoEForConditionalGeneration(moe_config)
    
    print("开始复制权重...")
    
    # 获取 Dense 模型的所有权重
    dense_state_dict = dense_model.state_dict()
    moe_state_dict = moe_model.state_dict()
    
    # 用于匹配 MLP 层的正则表达式
    mlp_pattern = re.compile(r'model\.language_model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight')
    
    # 复制权重
    for name, param in dense_state_dict.items():
        mlp_match = mlp_pattern.match(name)
        
        if mlp_match:
            # 处理 MLP 层权重
            layer_idx = mlp_match.group(1)
            proj_type = mlp_match.group(2)
            
            # 检查该层是否为 MoE 层
            is_moe_layer = ((int(layer_idx) + 1) % moe_config.decoder_sparse_step == 0) and (int(layer_idx) not in moe_config.mlp_only_layers)
            
            if is_moe_layer:
                # 复制到专家层
                for expert_idx in range(moe_config.num_experts):
                    expert_key = f"model.language_model.layers.{layer_idx}.mlp.experts.{expert_idx}.{proj_type}.weight"
                    if expert_key in moe_state_dict:
                        print(f"复制 {name} -> {expert_key}")
                        moe_state_dict[expert_key] = param.clone()
                
                # 复制到共享层
                shared_key = f"model.language_model.layers.{layer_idx}.mlp.shared_expert.{proj_type}.weight"
                if shared_key in moe_state_dict:
                    print(f"复制 {name} -> {shared_key}")
                    moe_state_dict[shared_key] = param.clone()
            else:
                # 非 MoE 层直接复制
                if name in moe_state_dict:
                    print(f"复制 {name}")
                    moe_state_dict[name] = param.clone()
        else:
            # 其他层直接复制
            if name in moe_state_dict:
                print(f"复制 {name}")
                moe_state_dict[name] = param.clone()
    
    # 加载权重到 MoE 模型
    missing_keys, unexpected_keys = moe_model.load_state_dict(moe_state_dict, strict=False)
    
    if missing_keys:
        print(f"警告: 以下键未被加载: {missing_keys}")
    if unexpected_keys:
        print(f"警告: 发现意外的键: {unexpected_keys}")
    
    # 创建输出目录
    os.makedirs(output_path, exist_ok=True)
    
    # 保存 MoE 模型
    print(f"保存 MoE 模型到 {output_path}")
    moe_model.save_pretrained(output_path)
    
    print("完成!")
    return moe_model

if __name__ == "__main__":
    # 示例用法
    dense_model_path = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-basecv/qiuhaibo/workspace/weights/huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct-modified"  # 替换为实际的 Dense 模型路径
    moe_config_path = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-basecv/lanxiaohan/MoT/transformers/ruby-test/qwen25vl_moe_config/config.json"  # 替换为实际的 MoE 配置路径
    output_path = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-basecv/qiuhaibo/workspace/weights/huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct-MoE"  # 替换为实际的输出路径
    
    moe_model = copy_dense_weights_to_moe(dense_model_path, moe_config_path, output_path)
