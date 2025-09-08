export PYTHONPATH="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-basecv-hl/hadoop-basecv/user/lanxiaohan/workspace/transformers_4.49.0_dev_package_w_router:$PYTHONPATH"
# export https_proxy=http://10.229.18.23:3128
export https_proxy=http://10.70.35.253:8412 && export http_proxy=http://10.70.35.253:8412
eval "$(/mnt/dolphinfs/ssd_pool/docker/user/hadoop-basecv-hl/hadoop-basecv/mllm_env/anaconda3/bin/conda shell.bash hook)"
conda activate mm-eureka-hl

CUDA_VISIBLE_DEVICES=1 python /mnt/dolphinfs/ssd_pool/docker/user/hadoop-basecv-hl/hadoop-basecv/user/lanxiaohan/workspace/transformers_4.49.0_dev_package_w_router/transformers/ruby-test/import_test_moe.py