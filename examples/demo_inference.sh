# Env activation 
# conda activate [env]

# Add transformers to PYTHONPATH
export PYTHONPATH="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-basecv-hl/hadoop-basecv/user/lanxiaohan/workspace/transformers_4.49.0_dev_package_w_router:$PYTHONPATH"
CUDA_VISIBLE_DEVICES=0 python demo_inference.py