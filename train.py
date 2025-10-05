import torch
from torch.utils.data import DataLoader
from dataset import SyntheticCleanlinessDataset
from model import UNet
import torch.nn as nn, torch.optim as optim
import os
from PIL import Image
import numpy as np

def save_tensor_image(tensor, path):
    arr = tensor.cpu().numpy()
    if arr.ndim==3:
        arr = np.transpose(arr, (1,2,0))
    else:
        arr = arr[0]
    Image.fromarray((arr*255).astype(np.uint8)).save(path)

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = SyntheticCleanlinessDataset(length=200, img_size=128)
    loader = DataLoader(ds, batch_size=8, shuffle=True)
    model = UNet().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    os.makedirs("outputs", exist_ok=True)

    for epoch in range(3):
        running = 0.0
        model.train()
        for imgs, masks in loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            preds = model(imgs)
            loss = criterion(preds, masks)
            loss.backward()
            optimizer.step()
            running += loss.item()
        print(f"Epoch {epoch+1}/3, Loss: {running/len(loader):.4f}")
        # save sample
        model.eval()
        with torch.no_grad():
            sample_img, sample_mask = ds[0]
            out = torch.sigmoid(model(sample_img.unsqueeze(0).to(device)))
            save_tensor_image(sample_img, f"outputs/sample_input_{epoch+1}.png")
            save_tensor_image(sample_mask, f"outputs/sample_mask_{epoch+1}.png")
            save_tensor_image(out[0], f"outputs/sample_pred_{epoch+1}.png")
        torch.save(model.state_dict(), "outputs/unet_latest.pth")

if __name__=="__main__":
    train()
