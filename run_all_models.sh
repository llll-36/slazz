#!/bin/bash
# 模型对比训练 — 逐个运行脚本
# 用法: bash run_all_models.sh

BASE="/home/lab/zhangxm/tzjzllllll/slazz"
PYTHON="/opt/anaconda3/bin/python3"

echo "==================== ConvLSTM ===================="
$PYTHON $BASE/train_all.py --model convlstm --checkpoint_dir $BASE/outputs/convlstm/
echo "==================== PredRNN ====================="
$PYTHON $BASE/train_all.py --model predrnn --checkpoint_dir $BASE/outputs/predrnn/
echo "==================== TCTN ===================="
$PYTHON $BASE/train_all.py --model tctn --checkpoint_dir $BASE/outputs/tctn/
echo "==================== SwinLSTM ===================="
$PYTHON $BASE/train_all.py --model swinlstm --checkpoint_dir $BASE/outputs/swinlstm/
echo "==================== UniOcean ===================="
$PYTHON $BASE/train_all.py --model uniocean --checkpoint_dir $BASE/outputs/uniocean/

echo "====== 全部跑完 ======"
nohup /opt/anaconda3/bin/python3 /home/lab/zhangxm/tzjzll/slazz/train_all.py --model convlstm --checkpoint_dir /home/lab/zhangxm/tzjzll/slazz/outputs/convlstm/ > logs_convlstm.log 2>&1 &
nohup /opt/anaconda3/bin/python3 /home/lab/zhangxm/tzjzll/slazz/train_all.py --model predrnn --checkpoint_dir /home/lab/zhangxm/tzjzll/slazz/outputs/predrnn/ > logs_predrnn.log 2>&1 &
nohup /opt/anaconda3/bin/python3 /home/lab/zhangxm/tzjzll/slazz/train_all.py --model tctn --checkpoint_dir /home/lab/zhangxm/tzjzll/slazz/outputs/tctn/ > logs_tctn.log 2>&1 &
nohup /opt/anaconda3/bin/python3 /home/lab/zhangxm/tzjzll/slazz/train_all.py --model swinlstm --checkpoint_dir /home/lab/zhangxm/tzjzll/slazz/outputs/swinlstm/ > logs_swinlstm.log 2>&1 &
nohup /opt/anaconda3/bin/python3 /home/lab/zhangxm/tzjzll/slazz/train_all.py --model uniocean --checkpoint_dir /home/lab/zhangxm/tzjzll/slazz/outputs/uniocean/ > logs_uniocean.log 2>&1 &
