import torch
from thop import profile
import yaml
from model.net import TiDFuse  # 确保路径没问题
import argparse

def load_config(yaml_path):
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def main(config_path):

    config = load_config(config_path)
    model_cfg = config['model']['net']['params']

    unet_cfg = model_cfg['unet_cfg']
    LE_cfg = model_cfg['LE_cfg']
    LD_cfg = model_cfg['LD_cfg']


    model = TiDFuse(unet_cfg=unet_cfg, LE_cfg=LE_cfg, LD_cfg=LD_cfg).cuda()
    model.eval()


    t = torch.randint(0, 1000, (1,), dtype=torch.long).cuda()
    LE_ir = torch.randn(1, 8, 256, 256).cuda()
    LE_vi = torch.randn(1, 8, 256, 256).cuda()
    text = torch.randn(1, 15, 768).cuda()


    flops, params = profile(model, inputs=(t, LE_ir, LE_vi, text))

    print(f"✅ FLOPs: {flops / 1e9:.3f} G")
    print(f"✅ Params: {params / 1e6:.3f} M")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='E:/WWWWWL/TiDFuse/configs/train/train.yaml', help='Path to config YAML file')
    args = parser.parse_args()

    main(args.config)
