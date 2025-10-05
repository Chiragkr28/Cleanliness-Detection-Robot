import torch
from model import UNet
from dataset import SyntheticCleanlinessDataset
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

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = UNet().to(device)
model.load_state_dict(torch.load("outputs/unet_latest.pth", map_location=device))
model.eval()

os.makedirs("inference_outputs", exist_ok=True)
ds = SyntheticCleanlinessDataset(length=5, img_size=128)

with torch.no_grad():
    for i in range(len(ds)):
        img, mask = ds[i]
        out = torch.sigmoid(model(img.unsqueeze(0).to(device)))
        save_tensor_image(img, f"inference_outputs/input_{i}.png")
        save_tensor_image(mask, f"inference_outputs/mask_{i}.png")
        save_tensor_image(out[0], f"inference_outputs/pred_{i}.png")
print("Inference completed.")
