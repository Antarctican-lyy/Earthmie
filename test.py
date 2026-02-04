# test.py
import torch
import numpy as np
import matplotlib.pyplot as plt
from MiniUNet import MiniUNet

def visualize_results(model_path='unet_epoch_50.pth'):
    device = torch.device('cpu')
    model = MiniUNet()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # 生成测试样本
    img_size = 64
    x = np.linspace(-1, 1, img_size)
    y = np.linspace(-1, 1, img_size)
    x, y = np.meshgrid(x, y)
    r = 0.4
    clean = (x**2 + y**2) < r**2
    clean = clean.astype(np.float32)
    
    noisy = clean + np.random.randn(img_size, img_size) * 0.4
    noisy = np.clip(noisy, 0, 1)
    
    # 预测
    with torch.no_grad():
        input_tensor = torch.from_numpy(noisy).unsqueeze(0).unsqueeze(0).float()
        denoised = model(input_tensor).squeeze().numpy()
    
    # 可视化
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    titles = ['Noisy Input', 'Denoised Output', 'Ground Truth']
    images = [noisy, denoised, clean]
    
    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img, cmap='gray')
        ax.set_title(title)
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('denoise_result.png', dpi=100)
    plt.show()
    
    # 计算PSNR
    mse = np.mean((denoised - clean) ** 2)
    psnr = 20 * np.log10(1.0 / np.sqrt(mse)) if mse > 0 else float('inf')
    print(f"PSNR: {psnr:.2f} dB")

if __name__ == '__main__':
    visualize_results()