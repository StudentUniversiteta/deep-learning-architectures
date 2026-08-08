import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
from torchmetrics.image.fid import FrechetInceptionDistance

class Generator(nn.Module):
    def __init__(self, noise_dim):
        super(Generator, self).__init__()
        self.main = nn.Sequential(
            nn.Linear(noise_dim, 7 * 7 * 256),
            nn.ReLU(True),
            nn.Unflatten(1, (256, 7, 7)),
            nn.ConvTranspose2d(256, 128, 5, stride=1, padding=2),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 1, 5, stride=2, padding=2, output_padding=1),
            nn.Tanh()
        )
    def forward(self, x): return self.main(x)

class DiscriminatorWithDropout(nn.Module):
    def __init__(self):
        super(DiscriminatorWithDropout, self).__init__()
        self.main = nn.Sequential(
            nn.Conv2d(1, 64, 5, stride=2, padding=2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.BatchNorm2d(64),
            nn.Dropout(0.3),
            nn.Conv2d(64, 128, 5, stride=2, padding=2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.BatchNorm2d(128),
            nn.Dropout(0.3),
            nn.Flatten(),
            nn.Linear(7 * 7 * 128, 1)
        )
    def forward(self, x): return self.main(x)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    NOISE_DIM = 100
    gen = Generator(NOISE_DIM).to(device)
    disc = DiscriminatorWithDropout().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer_g = optim.Adam(gen.parameters(), lr=0.0001, betas=(0.5, 0.999))
    optimizer_d = optim.Adam(disc.parameters(), lr=0.0001, betas=(0.5, 0.999))
    
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    dataset = torchvision.datasets.MNIST(root='./data', train=True, transform=transform, download=True)
    loader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=True)
    
    for epoch in range(10):
        for i, (real_imgs, _) in enumerate(loader):
            real_imgs = real_imgs.to(device)
            b_size = real_imgs.size(0)
            
            # Train Discriminator
            disc.zero_grad()
            label = torch.ones(b_size, 1, device=device)
            output = disc(real_imgs)
            loss_r = criterion(output, label)
            
            noise = torch.randn(b_size, NOISE_DIM, device=device)
            fake_imgs = gen(noise)
            label.fill_(0)
            output = disc(fake_imgs.detach())
            loss_f = criterion(output, label)
            (loss_r + loss_f).backward()
            optimizer_d.step()
            
            # Train Generator
            gen.zero_grad()
            label.fill_(1)
            output = disc(fake_imgs)
            loss_g = criterion(output, label)
            loss_g.backward()
            optimizer_g.step()
            
        print(f"Epoch {epoch+1} finished.")

if __name__ == "__main__":
    main()