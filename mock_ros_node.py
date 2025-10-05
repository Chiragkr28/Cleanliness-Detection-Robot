import os, time
from PIL import Image
import torch
from model import UNet
from dataset import SyntheticCleanlinessDataset
import numpy as np

def save_tensor_image(tensor, path):
    arr = tensor.cpu().numpy()
    if arr.ndim==3:
        arr = np.transpose(arr,(1,2,0))
    else:
        arr = arr[0]
    Image.fromarray((arr*255).astype(np.uint8)).save(path)

def monitor(folder="mock_input", threshold=0.01, size=128):
    os.makedirs(folder, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet().to(device)
    model.load_state_dict(torch.load("outputs/unet_latest.pth", map_location=device))
    model.eval()
    seen = set()
    print("Monitoring folder:", folder)
    while True:
        files = [f for f in os.listdir(folder) if f.endswith(".png")]
        new_files = [f for f in files if f not in seen]
        for f in new_files:
            ds = SyntheticCleanlinessDataset(length=1, img_size=size)
            img, mask = ds[0]
            with torch.no_grad():
                out = torch.sigmoid(model(img.unsqueeze(0).to(device)))[0]
            area = (out>0.5).float().mean().item()
            print(f"File {f}, Dirty area: {area:.4f}")
            if area>threshold:
                print(f"ALERT! Dirty area exceeds threshold ({area:.3f} > {threshold})")
            save_tensor_image(out, os.path.join(folder, f"pred_{f}"))
            seen.add(f)
        time.sleep(2)

if __name__=="__main__":
    monitor()
