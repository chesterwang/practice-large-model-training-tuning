cd /home/chester/gitlab.chesterwang.com/1_practice-large-model-training-tuning/
#A800
#port=34166
#hostname=root@connect.nma1.seetacloud.com
#V100
port=29930
hostname=root@region-46.seetacloud.com
rsync -av -e "ssh -p ${port}" --exclude='uv.lock' --exclude='.venv' --exclude='.git' .  ${hostname}:/root/workspace/1_practice-large-model-training-tuning

