# 模型对比 — 运行指令（直接在终端逐条复制粘贴）

P="/home/lab/zhangxm/tzjzllllll"
PY=/opt/anaconda3/bin/python3

# 先上传最新文件
scp "D:/PycharmProjects/slazz/models/model_convlstm.py" zhangxm@<IP>:$P/slazz/models/
scp "D:/PycharmProjects/slazz/train_all.py" zhangxm@<IP>:$P/slazz/

# ==============================================
# 创建输出目录
# ==============================================
mkdir -p $P/slazz/outputs/convlstm
mkdir -p $P/slazz/outputs/predrnn
mkdir -p $P/slazz/outputs/tctn
mkdir -p $P/slazz/outputs/swinlstm
mkdir -p $P/slazz/outputs/uniocean

# ==============================================
# 1. ConvLSTM
# ==============================================
$PY $P/slazz/train_all.py --model convlstm --checkpoint_dir $P/slazz/outputs/convlstm/

# ==============================================
# 2. PredRNN
# ==============================================
$PY $P/slazz/train_all.py --model predrnn --checkpoint_dir $P/slazz/outputs/predrnn/

# ==============================================
# 3. TCTN
# ==============================================
$PY $P/slazz/train_all.py --model tctn --checkpoint_dir $P/slazz/outputs/tctn/

# ==============================================
# 4. SwinLSTM
# ==============================================
$PY $P/slazz/train_all.py --model swinlstm --checkpoint_dir $P/slazz/outputs/swinlstm/

# ==============================================
# 5. UniOcean
# ==============================================
$PY $P/slazz/train_all.py --model uniocean --checkpoint_dir $P/slazz/outputs/uniocean/


nohup /opt/anaconda3/bin/python3 /home/lab/zhangxm/tzjzll/slazz/train_all.py --model convlstm --checkpoint_dir /home/lab/zhangxm/tzjzll/slazz/outputs/convlstm/ > logs_convlstm.log 2>&1 &
nohup /opt/anaconda3/bin/python3 /home/lab/zhangxm/tzjzll/slazz/train_all.py --model predrnn --checkpoint_dir /home/lab/zhangxm/tzjzll/slazz/outputs/predrnn/ > logs_predrnn.log 2>&1 &
nohup /opt/anaconda3/bin/python3 /home/lab/zhangxm/tzjzll/slazz/train_all.py --model tctn --checkpoint_dir /home/lab/zhangxm/tzjzll/slazz/outputs/tctn/ > logs_tctn.log 2>&1 &
nohup /opt/anaconda3/bin/python3 /home/lab/zhangxm/tzjzll/slazz/train_all.py --model swinlstm --checkpoint_dir /home/lab/zhangxm/tzjzll/slazz/outputs/swinlstm/ > logs_swinlstm.log 2>&1 &
nohup /opt/anaconda3/bin/python3 /home/lab/zhangxm/tzjzll/slazz/train_all.py --model uniocean --checkpoint_dir /home/lab/zhangxm/tzjzll/slazz/outputs/uniocean/ > logs_uniocean.log 2>&1 &


nohup /opt/anaconda3/bin/python3 /home/lab/zhangxm/tzjzllllll/slazz/train_all.py --model convlstm --checkpoint_dir /home/lab/zhangxm/tzjzllllll/slazz/outputs/convlstm/ > logs_convlstm.log 2>&1 &
nohup /opt/anaconda3/bin/python3 /home/lab/zhangxm/tzjzllllll/slazz/train_all.py --model predrnn --checkpoint_dir /home/lab/zhangxm/tzjzllllll/slazz/outputs/predrnn/ > logs_predrnn.log 2>&1 &
nohup /opt/anaconda3/bin/python3 /home/lab/zhangxm/tzjzllllll/slazz/train_all.py --model tctn --checkpoint_dir /home/lab/zhangxm/tzjzllllll/slazz/outputs/tctn/ > logs_tctn.log 2>&1 &
    
/opt/anaconda3/bin/python3 /home/lab/zhangxm/tzjzllllll/slazz/train_all.py --model uniocean --checkpoint_dir /home/lab/zhangxm/tzjzllllll/slazz/outputs/uniocean/ 

