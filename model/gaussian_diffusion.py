from functools import partial
from typing import Tuple

import torch
from torch import nn
import numpy as np
from inspect import isfunction
from .loss import L_Grad, L_SSIM
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class MyModel(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.conv = nn.Conv2d(2 * C, C, kernel_size=1)

    def forward(self, D):
        D_reduced = self.conv(D)
        return D_reduced


def make_beta_schedule(schedule, n_timestep, linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3):
    if schedule == "linear":
        betas = (
            np.linspace(linear_start ** 0.5, linear_end ** 0.5, n_timestep, dtype=np.float64) ** 2
        )

    elif schedule == "cosine":
        timesteps = (
            np.arange(n_timestep + 1, dtype=np.float64) / n_timestep + cosine_s
        )
        alphas = timesteps / (1 + cosine_s) * np.pi / 2
        alphas = np.cos(alphas).pow(2)
        alphas = alphas / alphas[0]
        betas = 1 - alphas[1:] / alphas[:-1]
        betas = np.clip(betas, a_min=0, a_max=0.999)

    elif schedule == "sqrt_linear":
        betas = np.linspace(linear_start, linear_end, n_timestep, dtype=np.float64)
    elif schedule == "sqrt":
        betas = np.linspace(linear_start, linear_end, n_timestep, dtype=np.float64) ** 0.5
    else:
        raise ValueError(f"schedule '{schedule}' unknown.")
    return betas


def extract_into_tensor(a: torch.Tensor, t: torch.Tensor, x_shape: Tuple[int]) -> torch.Tensor:
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d

class Diffusion(nn.Module):

    def __init__(
        self,
        timesteps=200,
        beta_schedule="linear",
        loss_type="l2",
        linear_start=1e-4,
        linear_end=2e-2,
        cosine_s=8e-3,
        parameterization="eps"
    ):
        super().__init__()
        self.num_timesteps = timesteps
        self.beta_schedule = beta_schedule
        self.linear_start = linear_start
        self.linear_end = linear_end
        self.cosine_s = cosine_s
        assert parameterization in ["eps", "x0", "v"], "currently only supporting 'eps' and 'x0' and 'v'"
        self.parameterization = parameterization
        self.loss_type = loss_type
        
        betas = make_beta_schedule(beta_schedule, timesteps, linear_start=linear_start, linear_end=linear_end,
                                   cosine_s=cosine_s)
        alphas = 1. - betas

        self.betas1 = torch.from_numpy(betas).float()
        alphas_cumprod = np.cumprod(alphas, axis=0)
        sqrt_alphas_cumprod = np.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = np.sqrt(1. - alphas_cumprod)

        self.betas = betas
        self.register("sqrt_alphas_cumprod", sqrt_alphas_cumprod)
        self.register("sqrt_one_minus_alphas_cumprod", sqrt_one_minus_alphas_cumprod)
        self.loss_func = nn.MSELoss(reduction='mean').cuda()
        self.grad_loss = L_Grad().cuda()
        self.ssim_loss = L_SSIM().cuda()
    
    def register(self, name: str, value: np.ndarray) -> None:
        self.register_buffer(name, torch.tensor(value, dtype=torch.float32))

    def q_sample(self, x_start, t, noise):
        return (
            extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
            extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def get_v(self, x, noise, t):
        return (
            extract_into_tensor(self.sqrt_alphas_cumprod, t, x.shape) * noise -
            extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x.shape) * x
        )

    @staticmethod
    def compute_alpha(beta, t):
        beta = torch.cat([torch.zeros(1).to(beta.device), beta], dim=0)
        a = (1 - beta).cumprod(dim=0).index_select(0, t + 1).view(-1, 1, 1, 1)
        return a

    def get_loss(self, pred, target, mean=True):
        if self.loss_type == 'l1':
            loss = (target - pred).abs()
            if mean:
                loss = loss.mean()
        elif self.loss_type == 'l2':
            if mean:
                loss = torch.nn.functional.mse_loss(target, pred)
            else:
                loss = torch.nn.functional.mse_loss(target, pred, reduction='none')
        else:
            raise NotImplementedError("unknown loss type '{loss_type}'")
        return loss  #计算预测值pred和目标值target之间的损失




    def p_losses(self, model, t, LE_ir, LE_vi, text):

        noise = torch.randn_like(LE_ir)
        x_start = LE_ir
        x_start2 = LE_vi
        x_noisy1 = self.q_sample(x_start=x_start, t=t, noise=noise)
        x_noisy2 = self.q_sample(x_start=x_start2, t=t, noise=noise)
        x_noisy_1 = torch.cat([x_noisy1, LE_ir], dim=1)
        x_noisy_2 = torch.cat([x_noisy2, LE_vi], dim=1)
        pred_noise = model(t, x_noisy_1, x_noisy_2, text)

        loss_simple = self.get_loss(pred_noise, noise, mean=False).mean()


        return loss_simple


    def sample_training(self, model,  b, LE_ir, LE_vi, text, eta=1.):   # train-reverse      cldm, z_0, b, cond_ir, cond_vi, cond_txt
        skip = self.num_timesteps // 10
        seq = range(0, self.num_timesteps, skip)
        n, c, h, w = LE_ir.shape
        seq_next = [-1] + list(seq[:-1])
        x = torch.randn(n, c, h, w, device=LE_ir.device)
        xs = [x]
        for i, j in zip(reversed(seq), reversed(seq_next)):  # 初始化的随机噪声
            t = (torch.ones(n) * i).to(x.device)
            next_t = (torch.ones(n) * j).to(x.device)
            at = self.compute_alpha(b, t.long())
            at_next = self.compute_alpha(b, next_t.long())
            xt = xs[-1].to(x.device)  # xt的列表

            LE_ir1 = torch.cat([xt, LE_ir], dim=1)
            LE_vi1 = torch.cat([xt, LE_vi], dim=1)

            et = model( t, LE_ir1, LE_vi1, text)  # 预估噪声

            x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()

            c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt()
            c2 = ((1 - at_next) - c1 ** 2).sqrt()
            xt_next = at_next.sqrt() * x0_t + c1 * torch.randn_like(x) + c2 * et  # 去噪 xT——Xt
            xs.append(xt_next.to(x.device))
        return xs[-1]
