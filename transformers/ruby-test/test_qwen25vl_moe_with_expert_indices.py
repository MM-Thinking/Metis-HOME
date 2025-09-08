import os
import torch
import unittest
from transformers import AutoConfig
from transformers.testing_utils import require_torch, torch_device

try:
    from transformers.models.qwen2_5_vl_moe.modeling_qwen2_5_vl_moe import Qwen2_5_VLMoEForConditionalGeneration
    has_qwen2_5_vl_moe = True
except ImportError:
    has_qwen2_5_vl_moe = False


@require_torch
class TestQwen25VLMoEWithExpertIndices(unittest.TestCase):
    @unittest.skipIf(not has_qwen2_5_vl_moe, "Qwen2_5_VLMoE not available")
    def test_qwen25vl_moe_with_expert_indices(self):
        """测试使用专家索引的 Qwen2_5_VLMoEForConditionalGeneration 模型"""
        # 加载配置
        config_path = os.path.join(os.path.dirname(__file__), "qwen25vl_moe_config", "config.json")
        config = AutoConfig.from_pretrained(config_path)
        
        # 创建模型
        model = Qwen2_5_VLMoEForConditionalGeneration(config)
        model.eval()
        
        # 创建假输入
        batch_size = 2
        seq_length = 10
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_length), device=torch_device)
        attention_mask = torch.ones((batch_size, seq_length), device=torch_device)
        
        # 创建专家索引
        expert_indices = torch.zeros((batch_size, seq_length), dtype=torch.long, device=torch_device)
        expert_indices[1::2, :] = 1 
        
        # 创建假图像输入
        pixel_values = torch.rand(1, 3, 224, 224, device=torch_device)
        image_grid_thw = torch.tensor([[1, 16, 16]], device=torch_device)
        
        # 前向传播
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                expert_indices=expert_indices,
            )
        
        # 检查输出
        self.assertIsNotNone(outputs)
        self.assertIsNotNone(outputs.logits)
        self.assertEqual(outputs.logits.shape, (batch_size, seq_length, config.vocab_size))
        
        # 测试生成功能
        generated_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            expert_indices=expert_indices,
            max_length=20,
            num_beams=1,
        )
        
        self.assertIsNotNone(generated_ids)
        self.assertTrue(generated_ids.shape[1] > seq_length)


if __name__ == "__main__":
    unittest.main()