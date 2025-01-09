import torch


# ----------
#  Training
# ----------

class lsgan:
    def __init__(self, gen, dis, lr, n_critic, gan_epoch, batch_size, device):
        self.gen = gen
        self.dis = dis
        self.n_critic = n_critic
        self.gan_epoch = gan_epoch
        self.batch_size = batch_size
        self.device = device
        self.z_size = self.gen.input_size

        self.gen.to(device)
        self.dis.to(device)

        self.optimizer_G = torch.optim.Adam(self.gen.parameters(), lr=lr, betas=(0.5, 0.999))
        self.optimizer_D = torch.optim.Adam(self.dis.parameters(), lr=lr, betas=(0.5, 0.999))

        self.step_train = 0

    def gan_train(self, buffer):
        self.gen.train()
        self.dis.train()
        d_losses, g_losses = [], []
        for _ in range(self.gan_epoch):
            data, label = buffer.sample_from_buffer(self.batch_size)
            d_loss, g_loss = self.gan_update(data, label)
            d_losses.append(d_loss)
            if g_loss is not None:
                g_losses.append(g_loss)

        return d_losses, g_losses

    def gan_update(self, real_data, real_label):
        # data: [batch_size, gen_input_size]
        # label: [batch_size, 1]
        d_loss, g_loss = None, None
        # Configure input
        batch_size = real_data.shape[0]
        real_data = torch.tensor(real_data, dtype=torch.float32, device=self.device)
        real_label = torch.tensor(real_label, dtype=torch.float32, device=self.device)

        # ---------------------
        #  Train Discriminator
        # ---------------------

        self.optimizer_D.zero_grad()

        # Sample noise as generator input
        z = torch.randn([batch_size, self.z_size], dtype=torch.float32, device=self.device)

        # Generate a batch of images
        fake_data = self.gen(z)

        # Real images
        real_validity = self.dis(real_data)
        real_fake_label = torch.ones_like(real_label, dtype=torch.float32, device=self.device) - real_label
        # Fake images
        fake_validity = self.dis(fake_data)
        # Adversarial loss
        d_loss = (torch.mean(real_label * (real_validity - 1) ** 2)
                  + torch.mean(real_fake_label * (real_validity + 1) ** 2)
                   + torch.mean((fake_validity + 1) ** 2))

        d_loss.backward()
        self.optimizer_D.step()

        self.optimizer_G.zero_grad()

        # Train the generator every n_critic steps
        if self.step_train % self.n_critic == 0:
            # -----------------
            #  Train Generator
            # -----------------

            # Generate a batch of images
            z = torch.randn([batch_size, self.z_size], dtype=torch.float32, device=self.device)
            fake_data = self.gen(z)
            # Loss measures generator's ability to fool the discriminator
            # Train on fake images
            fake_validity = self.dis(fake_data)
            g_loss = torch.mean(fake_validity ** 2)

            g_loss.backward()
            self.optimizer_G.step()

        self.step_train += 1

        if g_loss is None:
            return d_loss.item(), None
        else:
            return d_loss.item(), g_loss.item()

    def save_net(self, save_file, name=None):
        if name is None:
            torch.save(self.gen.state_dict(), f"{save_file}/gen.pth")
            torch.save(self.dis.state_dict(), f"{save_file}/dis.pth")
        else:
            torch.save(self.gen.state_dict(), f"{save_file}/gen" + name + ".pth")
            torch.save(self.dis.state_dict(), f"{save_file}/dis" + name + ".pth")
