import torch.nn as nn
import torch
import math as m
from developsuit.DRL_utils.NN.nn_diff import MLPWithTimeEmbedding


def _cosine_variance_schedule(timesteps, epsilon=0.008):
    steps = torch.linspace(0, timesteps, steps=timesteps + 1, dtype=torch.float32)
    f_t = torch.cos(((steps / timesteps + epsilon) / (1.0 + epsilon)) * m.pi * 0.5) ** 2
    betas = torch.clip(1.0 - f_t[1:] / f_t[:timesteps], 0.0, 0.999)

    return betas


class Diffusion_Model(nn.Module):
    def __init__(self, output_dim, hidden_dim, time_embedding_dim, timesteps, device):
        super().__init__()
        self.timesteps = timesteps
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.device = device

        betas = _cosine_variance_schedule(timesteps)

        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=-1)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1. - alphas_cumprod))

        self.model = MLPWithTimeEmbedding(self.output_dim, self.hidden_dim, timesteps, time_embedding_dim)

        self.to(self.device)

    def forward(self, x, noise):
        # x:NCHW
        t = torch.randint(0, self.timesteps, (x.shape[0],), device=self.device)
        x_t = self.forward_diffusion(x, t, noise)
        pred_noise = self.model(x_t, t)

        return pred_noise

    @torch.no_grad()
    def sampling(self, n_samples, clipped_reverse_diffusion=True):
        x_t = torch.randn((n_samples, self.output_dim), device=self.device)
        for i in range(self.timesteps - 1, -1, -1):
            noise = torch.randn_like(x_t, device=self.device)
            t = torch.tensor([i] * n_samples, device=self.device)

            if clipped_reverse_diffusion:
                x_t = self.reverse_diffusion_with_clip(x_t, t, noise)
            else:
                x_t = self.reverse_diffusion(x_t, t, noise)

        return x_t

    def forward_diffusion(self, x_0, t, noise):
        assert x_0.shape == noise.shape
        # q(x_{t}|x_{t-1})
        return self.sqrt_alphas_cumprod.gather(-1, t).reshape(x_0.shape[0], 1) * x_0 + \
            self.sqrt_one_minus_alphas_cumprod.gather(-1, t).reshape(x_0.shape[0], 1) * noise

    @torch.no_grad()
    def reverse_diffusion(self, x_t, t, noise):
        """
        p(x_{t-1}|x_{t})-> mean,std

        pred_noise-> pred_mean and pred_std
        """
        pred = self.model(x_t, t)

        alpha_t = self.alphas.gather(-1, t).reshape(x_t.shape[0], 1)
        alpha_t_cumprod = self.alphas_cumprod.gather(-1, t).reshape(x_t.shape[0], 1)
        beta_t = self.betas.gather(-1, t).reshape(x_t.shape[0], 1)
        sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alphas_cumprod.gather(-1, t).reshape(x_t.shape[0], 1)
        mean = (1. / torch.sqrt(alpha_t)) * (x_t - ((1.0 - alpha_t) / sqrt_one_minus_alpha_cumprod_t) * pred)

        if t.min() > 0:
            alpha_t_cumprod_prev = self.alphas_cumprod.gather(-1, t - 1).reshape(x_t.shape[0], 1)
            std = torch.sqrt(beta_t * (1. - alpha_t_cumprod_prev) / (1. - alpha_t_cumprod))
        else:
            std = 0.0

        return mean + std * noise

    @torch.no_grad()
    def reverse_diffusion_with_clip(self, x_t, t, noise):
        '''
        p(x_{0}|x_{t}),q(x_{t-1}|x_{0},x_{t})->mean,std

        pred_noise -> pred_x_0 (clip to [-1.0,1.0]) -> pred_mean and pred_std
        '''
        pred = self.model(x_t, t)
        alpha_t = self.alphas.gather(-1, t).reshape(x_t.shape[0], 1)
        alpha_t_cumprod = self.alphas_cumprod.gather(-1, t).reshape(x_t.shape[0], 1)
        beta_t = self.betas.gather(-1, t).reshape(x_t.shape[0], 1)

        x_0_pred = torch.sqrt(1. / alpha_t_cumprod) * x_t - torch.sqrt(1. / alpha_t_cumprod - 1.) * pred
        x_0_pred.clamp_(-1., 1.)

        if t.min() > 0:
            alpha_t_cumprod_prev = self.alphas_cumprod.gather(-1, t - 1).reshape(x_t.shape[0], 1)
            mean = (beta_t * torch.sqrt(alpha_t_cumprod_prev) / (1. - alpha_t_cumprod)) * x_0_pred + \
                   ((1. - alpha_t_cumprod_prev) * torch.sqrt(alpha_t) / (1. - alpha_t_cumprod)) * x_t

            std = torch.sqrt(beta_t * (1. - alpha_t_cumprod_prev) / (1. - alpha_t_cumprod))
        else:
            mean = (beta_t / (1. - alpha_t_cumprod)) * x_0_pred  # alpha_t_cumprod_prev=1 since 0!=1
            std = 0.0

        return mean + std * noise
