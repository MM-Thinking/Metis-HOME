export PYTHONPATH="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-basecv/lanxiaohan/MoT/transformers/src:$PYTHONPATH"
export PYTHONPATH="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-basecv/lanxiaohan/MoT/transformers_4.49.0_dev_package:$PYTHONPATH"
export https_proxy=http://10.229.18.23:3128
eval "$('/mnt/dolphinfs/hdd_pool/docker/user/hadoop-basecv/lanxiaohan/anaconda3/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
conda activate mm-eureka
echo "conda activate mm-eureka"