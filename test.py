from argparse import ArgumentParser
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator
from accelerate.utils import set_seed
from einops import rearrange
import torch.nn.functional as F
import numpy as np
from model import  Diffusion
from model import TiDFuse
from utils.common import instantiate_from_config
import time
from utils.H5_read import H5ImageTextDataset
from utils.img_read_save import img_save
import os
from imageio import imsave
import matplotlib.pyplot as plt

def make_floor(path1, path2):
    path = os.path.join(path1, path2)
    if os.path.exists(path) is False:
        os.makedirs(path)
    return path

def save_feat(index, C, feat, y, result_path):
    # 将特征值放大255倍，方便保存为图像（像素值通常0~255）
    feat = feat * 255
    # 注释掉的代码是另一种归一化方式：把[-1,1]区间映射到[0,255]
    # feat = (feat / 2 + 0.5) * 255

    # 创建目录： result_path/feat/
    feat_path = make_floor(result_path, "feat")
    # 创建目录： result_path/feat/index/  (index是传入的索引，分批保存)
    index_irfeat_path = make_floor(feat_path, str(index))

    # 遍历所有通道
    for c in range(C):
        # 从feat取出第c通道数据，形状应该是[B, C, H, W]中的一张图片 [B, c, H, W]
        ir_temp = feat[:, c, :, :].squeeze()

        # 转到CPU，裁剪像素值到0~255，转为numpy数组
        feat_ir = ir_temp.cpu().clamp(0, 255).data.numpy()

        # 转成uint8格式，方便保存为图像文件
        feat_ir = feat_ir.astype(np.uint8)

        # 拼接文件名，包含 y 和通道号 c
        ir_feat_filenames = 'ir_feat_C' + str(y) + str(c) + '.png'
        # 拼接最终保存路径
        ir_atten_path = index_irfeat_path + '/' + ir_feat_filenames
        # 保存图像
        imsave(ir_atten_path, feat_ir)





device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main(args) -> None:
    # Setup accelerator:
    accelerator = Accelerator(split_batches=True)
    set_seed(231)
    device = accelerator.device

    cfg = OmegaConf.load(args.config)

    # Create model:
    net: TiDFuse = instantiate_from_config(cfg.model.net)

    modo = torch.load(cfg.test.modo_path, map_location="cuda")
    net.load_state_dict(modo, strict=True)
    print("Loaded model keys:", list(modo.keys())[:5])
    print("Model structure:", net)
    diffusion: Diffusion = instantiate_from_config(cfg.model.diffusion)


    # Setup data:

    loader = DataLoader(
        dataset=H5ImageTextDataset(dataset), batch_size=1,
        num_workers=1,
        shuffle=False, drop_last=False
    )

    # Prepare models for training:
    net.eval().to(device)
    # swinir.eval().to(device)
    diffusion.to(device)
    net,  loader = accelerator.prepare(net, loader)
    loader = accelerator.prepare(loader)

    pure_net: TiDFuse = accelerator.unwrap_model(net)


    test_result_path = './result/'

    for img_ir, img_vi, text, index in loader:
    # for img_ir, img_vi, ir_text, vi_text, sample_name in loader:
        ir = rearrange(img_ir, "b c h w -> b c h w").contiguous().float().to(device)
        vi = rearrange(img_vi, "b c h w -> b c h w").contiguous().float().to(device)

        text = text.squeeze(1).to(device)

        # ir_text = ir_text.squeeze(1).to(device)
        # vi_text = vi_text.squeeze(1).to(device)
        n, c, h, w = ir.shape

        img_h_16 = int(32 * np.ceil(h / 32.0))
        img_w_16 = int(32 * np.ceil(w / 32.0))
        ir = F.pad(ir, (0, img_w_16 - w, 0, img_h_16 - h), 'reflect')
        vi = F.pad(vi, (0, img_w_16 - w, 0, img_h_16 - h), 'reflect')


        with torch.no_grad():
            s = time.time()
            LE_ir, LE_vi, h1 = pure_net.LE(ir, vi)

            b = diffusion.betas1.to(LE_ir.device)

            z = diffusion.sample_training(net,  b, LE_ir, LE_vi, text)
            # save_feat(index=0, C=z.shape[1], feat=z, y="z", result_path="debug_features")
            f = pure_net.LD(z, h1)

            f = f[:,:,:h,:w]

            data_Fuse = (f - torch.min(f)) / (torch.max(f) - torch.min(f))
            fi = np.squeeze((data_Fuse * 255).detach().cpu().numpy())
            fi = fi.astype('uint8')
            img_save(fi, index[0], test_result_path)
            e= time.time()
            print(e-s)




if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument( "--config", type=str, default='configs/test/test.yaml', help='config.yaml path')
    parser.add_argument('--dataset_path', type=str, default="VLFDataset_h5/MSRS_test.h5", help='')
    args = parser.parse_args()
    dataset = args.dataset_path
    main(args)
