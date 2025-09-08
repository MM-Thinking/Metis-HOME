import os
import torch
import unittest
from transformers import AutoConfig
from transformers.testing_utils import require_torch, slow, torch_device

try:
    from transformers.models.qwen2_5_vl_moe.modeling_qwen2_5_vl_moe import Qwen2_5_VLMoEForConditionalGeneration
    has_qwen2_5_vl_moe = True
except ImportError:
    has_qwen2_5_vl_moe = False


@require_torch
class TestQwen25VLMoE(unittest.TestCase):
    @unittest.skipIf(not has_qwen2_5_vl_moe, "Qwen2_5_VLMoE not available")
    def test_qwen25vl_moe_forward(self):
        """测试 Qwen2_5_VLMoEForConditionalGeneration 模型的前向传播"""
        # 加载配置
        config_path = os.path.join(os.path.dirname(__file__), "qwen25vl_moe_config", "config.json")
        config = AutoConfig.from_pretrained(config_path)
        
        # 创建模型
        model = Qwen2_5_VLMoEForConditionalGeneration(config)
        model.eval()
        
        # 创建假输入
        batch_size = 1
        seq_length = 10
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_length), device=torch_device)
        attention_mask = torch.ones((batch_size, seq_length), device=torch_device)
        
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
            max_length=20,
            num_beams=1,
        )
        
        self.assertIsNotNone(generated_ids)
        self.assertTrue(generated_ids.shape[1] > seq_length)
    
    # @unittest.skipIf(not has_qwen2_5_vl_moe, "Qwen2_5_VLMoE not available")
    # def test_qwen25vl_moe_with_video(self):
    #     """测试 Qwen2_5_VLMoEForConditionalGeneration 模型处理视频输入"""
    #     # 加载配置
    #     config_path = os.path.join(os.path.dirname(__file__), "qwen25vl_moe_config", "config.json")
    #     config = AutoConfig.from_pretrained(config_path)
        
    #     # 创建模型
    #     model = Qwen2_5_VLMoEForConditionalGeneration(config)
    #     model.eval()
        
    #     # 创建假输入
    #     batch_size = 1
    #     seq_length = 10
    #     input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_length), device=torch_device)
    #     attention_mask = torch.ones((batch_size, seq_length), device=torch_device)
        
    #     # 创建假视频输入 (帧数, 通道, 高, 宽)
    #     num_frames = 4
    #     pixel_values_videos = torch.rand(num_frames, 3, 224, 224, device=torch_device)
    #     video_grid_thw = torch.tensor([[num_frames, 16, 16]], device=torch_device)
    #     second_per_grid_ts = torch.tensor([0.5], device=torch_device)
        
    #     # 前向传播
    #     with torch.no_grad():
    #         outputs = model(
    #             input_ids=input_ids,
    #             attention_mask=attention_mask,
    #             pixel_values_videos=pixel_values_videos,
    #             video_grid_thw=video_grid_thw,
    #             second_per_grid_ts=second_per_grid_ts,
    #         )
        
    #     # 检查输出
    #     self.assertIsNotNone(outputs)
    #     self.assertIsNotNone(outputs.logits)
    #     self.assertEqual(outputs.logits.shape, (batch_size, seq_length, config.vocab_size))


if __name__ == "__main__":
    unittest.main()
