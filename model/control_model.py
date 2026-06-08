import torch
import torch.nn as nn
from model.util import timestep_embedding
from model.unet import  UNetModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MyModel(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.conv = nn.Conv2d(2 * C, C, kernel_size=1)

    def forward(self, LE_ir, LE_vi):
        D = torch.cat([LE_ir, LE_vi], dim=1)
        D_reduced = self.conv(D)
        return D_reduced

class ControlledUnetModel(UNetModel):
    def forward(self,  timesteps=None, LE_ir=None, LE_vi=None, text= None ):
        # print(LE_ir.shape)
        hs_ir = []
        hs_vi = []
        t_emb = timestep_embedding(timesteps, self.model_channels, repeat_only=False)
        emb = self.time_embed(t_emb)

        for module in self.input_blocks:
            LE_ir = module(LE_ir, emb)
            LE_vi = module(LE_vi, emb)
            hs_ir.append(LE_ir)
            hs_vi.append(LE_vi)
        # for i, tensor in enumerate(hs_ir):
        #     print(f"Tensor {i} shape: {tensor.shape}")

        C = LE_ir.shape[1]
        Fusion_model =MyModel(C).to(device)
        D = Fusion_model(LE_ir, LE_vi)

        h = self.middle_block(D, emb)

        attn_map = {0: 8, 1: 7, 3: 5, 4: 4, 6: 2, 7: 1}
        # attn_map = {0: 11, 1: 10, 3: 8, 4: 7, 6: 5, 7: 4, 9: 2, 10: 1}
        # attn_map = {0: 8, 1: 7, 3: 5, 4: 4}
        for i, module in enumerate(self.output_blocks):
            # print(f"当前正在执行 output_blocks[{i}]")
            if i in attn_map:
                h = module(h, text,  hs_ir=hs_ir[attn_map[i]], hs_vi=hs_vi[attn_map[i]], emb=emb,
                           use_attention=True)
            else:
                try:
                    h = module(h, emb=emb, use_attention=False)
                except TypeError:
                    h = module(h)

        return self.out(h)
