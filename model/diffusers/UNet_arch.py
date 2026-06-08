import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import matplotlib.pyplot as plt
from mmcv.cnn.bricks import build_norm_layer
import functools
import os
from model.diffusers.module_util import (
    NonLinearity,
    Upsample, Downsample,
    default_conv,
    ResBlock,
    LinearAttention,
    PreNorm, Residual, Identity)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from thop import profile, clever_format

def save_feature_map(tensor, save_path, num_channels=4):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    feature = tensor.detach().cpu().numpy()
    feature = feature[0]  # 只保存第一张图 [C, H, W]

    for i in range(min(num_channels, feature.shape[0])):
        fmap = feature[i]
        plt.imshow(fmap, cmap='gray')
        plt.axis('off')
        plt.savefig(f"{save_path}_ch{i}.png", bbox_inches='tight', pad_inches=0)
        plt.close()


# class Encode(nn.Module):
#     def __init__(self, in_ch=1, out_ch=1, ch=64, ch_mult=[1, 2, 4], embed_dim=4):
#         super().__init__()
#         self.depth = len(ch_mult)
#
# #通过这行代码，创建了一个新的函数或类构造函数block_class，这个新的构造函数在创建ResBlock实例时，会自动使用default_conv作为卷积操作和NonLinearity()实例作为激活函数，而不需要在每次创建ResBlock实例时都显式地提供这些参数
#         block_class = functools.partial(ResBlock, conv=default_conv, act=NonLinearity())
#
#         self.init_conv1 = default_conv(in_ch, ch, 3)
#         self.init_conv2= default_conv(in_ch, ch, 3)
#         # layers
#         self.encoder1= nn.ModuleList([])
#         self.encoder2= nn.ModuleList([])
#
#
#         ch_mult = [1] + ch_mult
#
#         for i in range(self.depth):
#             dim_in = ch * ch_mult[i]
#             dim_out = ch * ch_mult[i+1]
#
#             self.encoder1.append(nn.ModuleList([
#                 block_class(dim_in=dim_in, dim_out=dim_in),
#                 block_class(dim_in=dim_in, dim_out=dim_in),
#                 Residual(PreNorm(dim_in, LinearAttention(dim_in))) if i == (self.depth-1) else Identity(),
#                 Downsample(dim_in, dim_out) if i != (self.depth-1) else default_conv(dim_in, dim_out)
#             ]))
#
#             self.encoder2.append(nn.ModuleList([
#                 block_class(dim_in=dim_in, dim_out=dim_in),
#                 block_class(dim_in=dim_in, dim_out=dim_in),
#                 Residual(PreNorm(dim_in, LinearAttention(dim_in))) if i == (self.depth - 1) else Identity(),
#                 Downsample(dim_in, dim_out) if i != (self.depth - 1) else default_conv(dim_in, dim_out)
#             ]))
#
#         mid_dim = ch * ch_mult[-1]
#
#         self.latent_conv1 =block_class(dim_in=mid_dim, dim_out=embed_dim)
#         self.latent_conv2 =block_class(dim_in=mid_dim, dim_out=embed_dim)
#
#         self.conv_fuse = nn.ModuleList()
#
#         self.num_channels = [ch*ch_mult[0], ch*ch_mult[0], ch*ch_mult[0], ch*ch_mult[1], ch*ch_mult[1], ch*ch_mult[2], ch*ch_mult[2], ch*ch_mult[3], ch*ch_mult[3]]
#         for i in range(len(self.num_channels)):
#
#             self.conv_fuse.append(
#                 nn.Sequential(
#                     nn.Conv2d(self.num_channels[i], self.num_channels[i], kernel_size=3, padding=1, stride=1,dilation=1, groups=1),
#                     nn.BatchNorm2d(self.num_channels[i]),
#                     # build_norm_layer(dict(type='BN'), self.num_channels[i])[1],
#                     nn.LeakyReLU(0.2, True),
#                 )
#             )
#
#     def check_image_size(self, x, h, w):
#         s = int(math.pow(2, self.depth))
#         mod_pad_h = (s - h % s) % s
#         mod_pad_w = (s - w % s) % s
#         x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
#         return x
#
#     def forward(self, x):
#         self.H, self.W = x.shape[2:]
#         x = self.check_image_size(x, self.H, self.W)
#         # x2 = self.check_image_size(x2, self.H, self.W)
#
#         x = self.init_conv1(x)    # torch.Size([4, 64, 288, 384])
#         # x2 = self.init_conv2(x2)
#
#         # h2 = [x2]
#         h=[]
#         for b1, b2, attn, downsample in self.encoder1:
#             x = b1(x)
#             h.append(x)
#             x = b2(x)
#             x = attn(x)
#             h.append(x)
#             x = downsample(x)
#
#         x = self.latent_conv1(x)
#         # for b1, b2, attn, downsample in self.encoder2:
#         #     x2 = b1(x2)
#         #     h2.append(x2)
#         #
#         #     x2 = b2(x2)
#         #     x2 = attn(x2)
#         #     h2.append(x2)
#         #     x2 = downsample(x2)
#         # x2 = self.latent_conv2(x2)
#         # for i in range(len(h)):
#         #     # A = torch.cat((h1[i], h2[i]), dim=1)
#         #
#         #     x = self.conv_fuse[i](h1)  # 需要逐层的
#         #     h.append(x)
#         return x, h

class Encode(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, ch=64, ch_mult=[1, 2, 4, 4], embed_dim=4):
        super().__init__()
        self.depth = len(ch_mult)

        block_class = functools.partial(ResBlock, conv=default_conv, act=NonLinearity())

        self.init_conv1 = default_conv(in_ch, ch, 3)
        self.init_conv2 = default_conv(in_ch, ch, 3)
        # layers
        self.encoder1 = nn.ModuleList([])
        self.encoder2 = nn.ModuleList([])

        ch_mult = [1] + ch_mult
        for i in range(self.depth):
            dim_in = ch * ch_mult[i]
            dim_out = ch * ch_mult[i + 1]
            self.encoder1.append(nn.ModuleList([
                block_class(dim_in=dim_in, dim_out=dim_in),
                block_class(dim_in=dim_in, dim_out=dim_in),
                Residual(PreNorm(dim_in, LinearAttention(dim_in))) if i == (self.depth - 1) else Identity(),
                Downsample(dim_in, dim_out) if i != (self.depth - 1) else default_conv(dim_in, dim_out)
            ]))
            self.encoder2.append(nn.ModuleList([
                block_class(dim_in=dim_in, dim_out=dim_in),
                block_class(dim_in=dim_in, dim_out=dim_in),
                Residual(PreNorm(dim_in, LinearAttention(dim_in))) if i == (self.depth - 1) else Identity(),
                Downsample(dim_in, dim_out) if i != (self.depth - 1) else default_conv(dim_in, dim_out)
            ]))

        mid_dim = ch * ch_mult[-1]

        self.latent_conv1 = block_class(dim_in=mid_dim, dim_out=embed_dim)
        self.latent_conv2 = block_class(dim_in=mid_dim, dim_out=embed_dim)

        self.conv_fuse = nn.ModuleList()

        self.num_channels = [ch * ch_mult[0], ch * ch_mult[0], ch * ch_mult[0], ch * ch_mult[1], ch * ch_mult[1],
                             ch * ch_mult[2], ch * ch_mult[2], ch * ch_mult[3], ch * ch_mult[3]]
        for i in range(len(self.num_channels)):
            self.conv_fuse.append(
                nn.Sequential(
                    nn.Conv2d(self.num_channels[i] * 2, self.num_channels[i], kernel_size=3, padding=1, stride=1,
                              dilation=1, groups=1),
                    nn.BatchNorm2d(self.num_channels[i]),
                    # build_norm_layer(dict(type='BN'), self.num_channels[i])[1],
                    nn.LeakyReLU(0.2, True),
                )
            )

    def check_image_size(self, x, h, w):
        s = int(math.pow(2, self.depth))
        mod_pad_h = (s - h % s) % s
        mod_pad_w = (s - w % s) % s
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        return x

    def forward(self, x1, x2):
        self.H, self.W = x1.shape[2:]
        x1 = self.check_image_size(x1, self.H, self.W)
        x2 = self.check_image_size(x2, self.H, self.W)

        x1 = self.init_conv1(x1)
        x2 = self.init_conv2(x2)
        h1 = [x1]
        h2 = [x2]
        h = []
        for b1, b2, attn, downsample in self.encoder1:
            x1 = b1(x1)
            h1.append(x1)
            x1 = b2(x1)
            x1 = attn(x1)
            h1.append(x1)
            x1 = downsample(x1)

        x1 = self.latent_conv1(x1)
        for b1, b2, attn, downsample in self.encoder2:
            x2 = b1(x2)
            h2.append(x2)

            x2 = b2(x2)
            x2 = attn(x2)
            h2.append(x2)
            x2 = downsample(x2)
        x2 = self.latent_conv2(x2)
        for i in range(len(h1)):
            A = torch.cat((h1[i], h2[i]), dim=1)

            x = self.conv_fuse[i](A)  # 需要逐层的
            h.append(x)
        return x1, x2, h


class Decode(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, ch=64, ch_mult=[1, 2, 4], embed_dim=4):
        super().__init__()
        self.depth = len(ch_mult)

        block_class = functools.partial(ResBlock, conv=default_conv, act=NonLinearity())


        self.decoder = nn.ModuleList([])
        ch_mult = [1] + ch_mult
        for i in range(self.depth):
            dim_in = ch * ch_mult[i]
            dim_out = ch * ch_mult[i + 1]
            self.decoder.insert(0, nn.ModuleList([
                block_class(dim_in=dim_out + dim_in, dim_out=dim_out),
                block_class(dim_in=dim_out + dim_in, dim_out=dim_out),
                Residual(PreNorm(dim_out, LinearAttention(dim_out))) if i == (self.depth - 1) else Identity(),
                Upsample(dim_out, dim_in) if i != 0 else default_conv(dim_out, dim_in)
            ]))

        mid_dim = ch * ch_mult[-1]

        self.post_latent_conv =block_class(dim_in=embed_dim, dim_out=mid_dim)

        self.final_conv = nn.Conv2d(ch, out_ch, 3, 1, 1)


    def check_image_size(self, x, h, w):
        s = int(math.pow(2, self.depth))
        mod_pad_h = (s - h % s) % s
        mod_pad_w = (s - w % s) % s
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        return x

    def forward(self, x, h):
        x = self.post_latent_conv(x)
        for i, (b1, b2, attn, upsample) in enumerate(self.decoder):
            x = torch.cat([x, h[-(i * 2 + 1)]], dim=1)
            x = b1(x)
            x = torch.cat([x, h[-(i * 2 + 2)]], dim=1)
            x = b2(x)
            x = attn(x)
            x = upsample(x)
        x = self.final_conv(x + h[0])
        x=torch.tanh(x)

        return x



# class Decode(nn.Module):
#     def __init__(self, in_ch=1, out_ch=1, ch=64, ch_mult=[1, 2, 4], embed_dim=4):
#         super().__init__()
#         self.depth = len(ch_mult)
#
#         block_class = functools.partial(ResBlock, conv=default_conv, act=NonLinearity())
#
#         self.decoder = nn.ModuleList([])
#         ch_mult = [1] + ch_mult
#         for i in range(self.depth):
#             dim_in = ch * ch_mult[i]
#             dim_out = ch * ch_mult[i + 1]
#             self.decoder.insert(0, nn.ModuleList([
#                 block_class(dim_in=dim_out , dim_out=dim_out),
#                 block_class(dim_in=dim_out , dim_out=dim_out),
#                 Residual(PreNorm(dim_out, LinearAttention(dim_out))) if i == (self.depth - 1) else Identity(),
#                 Upsample(dim_out, dim_in) if i != 0 else default_conv(dim_out, dim_in)
#             ]))
#
#         mid_dim = ch * ch_mult[-1]
#
#         self.post_latent_conv = block_class(dim_in=embed_dim, dim_out=mid_dim)
#
#         self.final_conv = nn.Conv2d(ch, out_ch, 3, 1, 1)
#
#     def check_image_size(self, x, h, w):
#         s = int(math.pow(2, self.depth))
#         mod_pad_h = (s - h % s) % s
#         mod_pad_w = (s - w % s) % s
#         x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
#         return x
#
#     def forward(self, x, h):
#         x = self.post_latent_conv(x)
#         for i, (b1, b2, attn, upsample) in enumerate(self.decoder):
#             x = b1(x)
#             x = b2(x)
#             x = attn(x)
#             x = upsample(x)
#         x = self.final_conv(x)
#         save_feature_map(x, save_path=f"debug_features/step_{step}/final_output", num_channels=4)
#         return x













    # def forward(self, x, h):
    #
    #     x = self.post_latent_conv(x)  #->256
    #
    #     for i, (b1, b2, attn, upsample) in enumerate(self.decoder):
    #         print(x.shape)
    #         x = torch.cat([x, h[(i * 2 + 1)]], dim=1)
    #
    #         x = b1(x)   #->256
    #
    #         x = torch.cat([x, h[(i * 2 + 2)]], dim=1)
    #
    #         x = b2(x)  #->256
    #
    #         x = attn(x)
    #
    #         x = upsample(x)   #->128 + 上采样
    #
    #     x = self.final_conv(x + h[0])
    #     x = torch.tanh(x)
    #     return x



# net = Decode().to(device)
# imageA = torch.randn(1,4, 32, 32).to(device)  # 3通道 256x256 图片
# # imageB = torch.randn(1, 1, 256, 256).to(device)
# # text = torch.randn(1, 149,768).to(device)
# h = [   torch.randn(1, 64, 128, 128).to(device),
#
#          torch.randn(1, 128, 32, 32).to(device),
#          torch.randn(1, 128, 32, 32).to(device),
#          torch.randn(1, 64, 64, 64).to(device),
#          torch.randn(1, 64, 64, 64).to(device),
#          torch.randn(1, 64, 128, 128).to(device),
#          torch.randn(1, 64, 128, 128).to(device),
#          torch.randn(1, 32, 256, 256).to(device),
#          torch.randn(1, 64, 256, 256).to(device),
#          ]
# flops, params = profile(net, inputs=(imageA, h))
#
# print(f"FLOPs: {flops / 1e9:.3f} G")  # 转换为 GFLOPs
# print(f"Params: {params / 1e6:.3f} M")

