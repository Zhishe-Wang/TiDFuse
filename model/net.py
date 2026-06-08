
import torch
from torch import nn
from model.control_model import (
    ControlledUnetModel,
)

from model.diffusers.UNet_arch import Encode, Decode


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



class text_process(nn.Module):
    def __init__(self, in_channel, out_channel):  # 768, 256
        super(text_process, self).__init__()
        self.conv = nn.Conv1d(in_channel, out_channel, 1, 1, 0).cuda()

    def forward(self, x):
        x = self.conv(x.permute(0, 2, 1))
        x = torch.nn.functional.adaptive_avg_pool1d(x, 1)
        return x.permute(0, 2, 1)


class TiDFuse(nn.Module):

    def __init__(
            self,
            unet_cfg,
            LE_cfg,
            LD_cfg,
            hidden_dim=256,

    ):
        super().__init__()

        self.unet = ControlledUnetModel(**unet_cfg)
        self.LE = Encode(**LE_cfg).cuda()
        self.LD = Decode(**LD_cfg)
        self.text_process = text_process(768, hidden_dim)


    def forward(self,  t, LE_ir, LE_vi, text):


        text = self.text_process(text)
        # ir_text = self.text_process(ir_text)
        # vi_text = self.text_process(vi_text)

        LE_vi = LE_vi
        LE_ir = LE_ir


        eps = self.unet( timesteps=t, LE_ir=LE_ir, LE_vi=LE_vi, text=text)

        return eps

