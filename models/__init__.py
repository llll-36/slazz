"""统一模型接口"""
import sys, os, importlib.util

_model_dir = os.path.dirname(os.path.abspath(__file__))

def _load_module(name):
    """直接通过文件路径加载模块，绕过包注册问题"""
    path = os.path.join(_model_dir, name + '.py')
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

# TSTA_UNet 在 model/ 单数目录下
_tsta_path = os.path.join(_model_dir, '..', 'model', 'model.py')
_tsta_path = os.path.normpath(_tsta_path)
_spec = importlib.util.spec_from_file_location('model', _tsta_path)
_mod = importlib.util.module_from_spec(_spec)
sys.modules['model'] = _mod
_spec.loader.exec_module(_mod)
TSTA_UNet = _mod.TSTA_UNet

_mod = _load_module('model_convlstm')
ConvLSTM_ED = _mod.ConvLSTM_ED
ConvLSTMCell = _mod.ConvLSTMCell

_mod = _load_module('model_predrnn')
PredRNN = _mod.PredRNN

_mod = _load_module('model_tctn')
TCTN = _mod.TCTN

_mod = _load_module('model_swinlstm')
SwinLSTM = _mod.SwinLSTM

_mod = _load_module('model_union_ocean')
UniOcean = _mod.UniOcean

MODELS = {
    "tsta_unet": TSTA_UNet,
    "convlstm": ConvLSTM_ED,
    "predrnn": PredRNN,
    "tctn": TCTN,
    "swinlstm": SwinLSTM,
    "uniocean": UniOcean,
}

def get_model(name: str, obs_len=28, pred_len=14, base=8):
    if name not in MODELS:
        raise ValueError(f"Unknown model: {name}. Available: {list(MODELS.keys())}")
    return MODELS[name](obs_len=obs_len, pred_len=pred_len, base=base)
