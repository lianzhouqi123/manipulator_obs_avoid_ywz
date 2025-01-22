import torch
import torch.nn as nn
from torch.optim import AdamW
from developsuit.DRL_utils.utils.util import update_linear_schedule


class DDPM:
    def __init__(self, model, batch_size, timesteps, lr, epochs, device):
        self.device = device
        self.batch_size = batch_size
        self.timesteps = timesteps
        self.model = model
        self.epochs = epochs
        self.lr = lr

        self.optimizer = AdamW(model.parameters(), lr=lr)
        # self.scheduler = OneCycleLR(self.optimizer, lr, total_steps=epochs * len(train_dataloader), pct_start=0.25,
        #                        anneal_strategy='cos')
        self.loss_fn = nn.MSELoss(reduction='mean')

    def lr_decay(self, episode, episodes, min_lr=None):
        update_linear_schedule(self.optimizer, episode, episodes, self.lr, min_lr)

    def train(self, buffer):
        self.model.train()
        losses = []
        for ii in range(self.epochs):
            data_batch, label_batch = buffer.sample(batch_size=self.batch_size)

            data_batch = torch.tensor(data_batch, dtype=torch.float32, device=self.device)
            noise = torch.randn_like(data_batch, dtype=torch.float32, device=self.device)
            pred = self.model(data_batch, noise)

            loss = self.loss_fn(pred, noise)
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()

            losses.append(loss.detach().cpu().item())

        return losses

    def load_net(self, save_file, name=None):
        if name is None:
            model_path = save_file + "dmodel.pth"
        else:
            model_path = save_file + "dmodel" + name + ".pth"
        self.model.load_state_dict(torch.load(model_path, map_location='cuda', weights_only=True))

    def save_net(self, save_file, name=None):
        if name is None:
            torch.save(self.model.state_dict(), f"{save_file}/dmodel.pth")
        else:
            torch.save(self.model.state_dict(), f"{save_file}/dmodel" + name + ".pth")
