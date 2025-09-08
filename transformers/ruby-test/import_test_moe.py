from transformers import AutoProcessor
import torch  # 添加 torch 导入
from transformers.models.qwen2_5_vl_moe.modeling_qwen2_5_vl import Qwen2_5_VLMoEForConditionalGeneration
from qwen_vl_utils import process_vision_info

model_path = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-basecv-hl/hadoop-basecv/user/lanxiaohan/qwen25vl_moe_outputs/qwen25vlmoe_w_shared_router_full_rl_mlp_v2_sft_general_mixed_18k_zw_1x8_5e_bs64_co_1_fv/full/sft/checkpoint-400"
# "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-basecv-hl/hadoop-basecv/user/lanxiaohan/qwen25vl_moe_outputs/qwen25vlmoe_w_rounter_test" should be removed!
# "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-basecv-hl/hadoop-basecv/user/lanxiaohan/qwen25vl_moe_outputs/Qwen2.5-VL-RL-MLP-7B-Instruct-MoE"
# "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-basecv/qiuhaibo/workspace/weights/huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct-MoE"
# "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-basecv/lanxiaohan/qwen25vl_moe_outputs/debug_run/full/sft/checkpoint-10"
# "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-basecv/qiuhaibo/workspace/weights/huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct-MoE"
# default: Load the model on the available device(s)
model = Qwen2_5_VLMoEForConditionalGeneration.from_pretrained(
    model_path, torch_dtype=torch.bfloat16, device_map="auto"
)

# We recommend enabling flash_attention_2 for better acceleration and memory saving, especially in multi-image and video scenarios.
# model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
#     "Qwen/Qwen2.5-VL-7B-Instruct",
#     torch_dtype=torch.bfloat16,
#     attn_implementation="flash_attention_2",
#     device_map="auto",
# )

# default processor
processor = AutoProcessor.from_pretrained(model_path)

# The default range for the number of visual tokens per image in the model is 4-16384.
# You can set min_pixels and max_pixels according to your needs, such as a token range of 256-1280, to balance performance and cost.
# min_pixels = 256*28*28
# max_pixels = 1280*28*28
# processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", min_pixels=min_pixels, max_pixels=max_pixels)

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg",
            },
            {"type": "text", "text": "Describe this image."},
        ],
    }
]

# messages = [
#     {
#         "role": "user",
#         "content": [
#             {
#                 "type": "image",
#                 "image": "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-basecv/liufanfan/viz_test/train_39k/Processed-691528c1-e2e8-464c-80ba-4f986573ee7c-0.jpg",
#             },
#             {"type": "text", "text": "In the given diagram, AB is a chord of circle O. Line OC is perpendicular to OA and intersects tangent BC at point C, intersecting AB at point D. If angle OAB is 20°, what is the degree measure of angle OCB?"},
#         ],
#     }
# ]

general_mixed_v1_system_prompt = """You are a helpful assistant that solves questions and provides answers. When the user asks a question, you should analyze it and respond appropriately based on the question type.
For mathematical or logical reasoning questions with definitive answers:
- First think through the reasoning process within <think> </think> tags
- Then provide the final answer within <answer> </answer> tags
- The definitive answer must be formatted in LaTeX and wrapped using the \\boxed{} command
For general visual question answering (VQA) or open-ended questions:
- Use empty <think> </think> tags
- Provide your response within <answer> </answer> tags
- No \\boxed{} formatting is required for open-ended answers
Your response should always start with <think> and end with </answer>.
"""
eureka_qwen_system_prompt = """Solve the question. The user asks a question, and you solves it. You first thinks about the reasoning process in the mind and then provides the user with the answer. The answer is in latex format and wrapped in $...$. The final answer must be wrapped using the \\boxed{} command. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> Since $1+1=2$, so the answer is $2$. </think><answer> The answer is $\\boxed{2}$ </answer>, which means assistant's output should start with <think> and end with </answer>."""
add_system_prompt = True
if add_system_prompt:
    messages = [{
        "role": "system",
        "content": general_mixed_v1_system_prompt
    }] + messages

# Preparation for inference
text = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
image_inputs, video_inputs = process_vision_info(messages)
inputs = processor(
    text=[text],
    images=image_inputs,
    videos=video_inputs,
    padding=True,
    return_tensors="pt",
)
inputs = inputs.to(model.device)
# Inference: Generation of the output
print('inputs:', inputs)
# import pdb; pdb.set_trace()
generated_ids = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
generated_ids_trimmed = [
    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_text = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
)
print(output_text)