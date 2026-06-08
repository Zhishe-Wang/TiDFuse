import os
from argparse import ArgumentParser
import loss1
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator
from accelerate.utils import set_seed
from einops import rearrange
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from utils.H5_read import H5ImageTextDataset
from model import TiDFuse, Diffusion
from utils.common import instantiate_from_config



def main(args) -> None:
    # Setup accelerator:
    accelerator = Accelerator(split_batches=True)
    set_seed(231)
    device = accelerator.device

    cfg = OmegaConf.load(args.config)

    # Setup an experiment folder:
    if accelerator.is_local_main_process:
        exp_dir = cfg.train.exp_dir
        os.makedirs(exp_dir, exist_ok=True)
        ckpt_dir = os.path.join(exp_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        print(f"Experiment directory created at {exp_dir}")

    # Create model:
    net: TiDFuse = instantiate_from_config(cfg.model.net)


    diffusion: Diffusion = instantiate_from_config(cfg.model.diffusion)

    # Setup optimizer:
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.train.learning_rate)


    loader = DataLoader(
        dataset=H5ImageTextDataset(dataset), batch_size=cfg.train.batch_size,
        num_workers=cfg.train.num_workers,
        shuffle=True, drop_last=False
    )

    # Prepare models for training:
    net.train().to(device)
    diffusion.to(device)

    net, opt, loader = accelerator.prepare(net, opt, loader)
    pure_net: TiDFuse = accelerator.unwrap_model(net)

    # Variables for monitoring/logging purposes:
    global_step = 0
    max_steps = cfg.train.train_steps
    step_loss = []
    epoch = 0
    epoch_loss = []

    if accelerator.is_local_main_process:
        writer = SummaryWriter(exp_dir)
        print(f"Training for {max_steps} steps...")

    while global_step < max_steps:
        pbar = tqdm(iterable=None, disable=not accelerator.is_local_main_process, unit="batch", total=len(loader))


        for img_ir, img_vi, text, index in loader:
        # for img_ir, img_vi, ir_text, vi_text, sample_name in loader:
            ir = rearrange(img_ir, "b c h w -> b c h w").contiguous().float().to(device)
            vi = rearrange(img_vi, "b c h w -> b c h w").contiguous().float().to(device)

            # print(ir.shape)
            text = text.squeeze(1).to(device)
            # print(text.shape)
            # ir_text = ir_text.squeeze(1).to(device)
            # vi_text = vi_text.squeeze(1).to(device)
            # print('ir',ir.shape)
            LE_ir, LE_vi, h = pure_net.LE(ir,vi)
            # print('LE_ir',LE_ir.shape)
            b = diffusion.betas1.to(LE_ir.device)
            t = torch.randint(0, diffusion.num_timesteps, (LE_ir.shape[0],), device=device)

            loss_noise = diffusion.p_losses(net, t, LE_ir, LE_vi, text).cuda()

            # with torch.no_grad():
            z = diffusion.sample_training(net, b, LE_ir, LE_vi, text)
            # print('z',z.shape)
            f = pure_net.LD(z, h)

            g_content_loss = loss1.g_content_loss().cuda()

            loss_fuse = g_content_loss(ir, vi, f)

            # loss =  loss_noise + 5*loss_fuse
            loss =  5 * loss_fuse

            # print(f"[Step {global_step}] loss_fuse: {loss_fuse.item():.4f}, loss_noise: {loss_noise.item():.4f}")
            opt.zero_grad()
            accelerator.backward(loss)
            opt.step()

            accelerator.wait_for_everyone()

            global_step += 1
            step_loss.append(loss.item())
            epoch_loss.append(loss.item())
            pbar.update(1)
            pbar.set_description(f"Epoch: {epoch:04d}, Global Step: {global_step:07d}, Loss: {loss.item():.6f}")

            # Log loss values:
            if global_step % cfg.train.log_every == 0 and global_step > 0:
                # Gather values from all processes
                avg_loss = accelerator.gather(torch.tensor(step_loss, device=device).unsqueeze(0)).mean().item()
                step_loss.clear()
                if accelerator.is_local_main_process:
                    writer.add_scalar("loss/loss_simple_step", avg_loss, global_step)

            # Save checkpoint:
            if global_step % cfg.train.ckpt_every == 0 and global_step > 0:
                if accelerator.is_local_main_process:
                    checkpoint = pure_net.state_dict()
                    ckpt_path = f"{ckpt_dir}/{global_step:07d}.pt"
                    torch.save(checkpoint, ckpt_path)

        pbar.close()
        epoch += 1
        avg_epoch_loss = accelerator.gather(torch.tensor(epoch_loss, device=device).unsqueeze(0)).mean().item()
        epoch_loss.clear()
        if accelerator.is_local_main_process:
            writer.add_scalar("loss/loss_simple_epoch", avg_epoch_loss, global_step)

        pbar.close()
        epoch += 1
        avg_epoch_loss = accelerator.gather(torch.tensor(epoch_loss, device=device).unsqueeze(0)).mean().item()
        epoch_loss.clear()
        if accelerator.is_local_main_process:
            writer.add_scalar("loss/loss_simple_epoch", avg_epoch_loss, global_step)

    if accelerator.is_local_main_process:
        print("done!")
        writer.close()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, default='E:/WWWWWL/TiDFuse/configs/train/train.yaml',
                        help='comfig.yaml.path')
    parser.add_argument('--dataset_path', type=str, default="VLFDataset_h5\MSRS_train.h5", help='')
    args = parser.parse_args()
    dataset = args.dataset_path
    main(args)

