# generate_data.py
import numpy as np
import matplotlib.pyplot as plt
import os

def generate_synthetic_data(num_samples=1000, img_size=64):
    """生成合成噪声数据：干净圆圈 + 高斯噪声"""
    os.makedirs('data/train/clean', exist_ok=True)
    os.makedirs('data/train/noisy', exist_ok=True)
    
    for i in range(num_samples):
        # 创建干净图像（白色背景上的黑色圆圈）
        clean = np.ones((img_size, img_size), dtype=np.float32)
        x, y = np.meshgrid(np.linspace(-1, 1, img_size), 
                          np.linspace(-1, 1, img_size))
        r = 0.3 + 0.2 * np.random.rand()  # 随机半径
        circle = (x**2 + y**2) < r**2
        clean[circle] = 0  # 圆圈内部为0（黑色）
        
        # 添加高斯噪声
        noisy = clean + np.random.randn(img_size, img_size) * 0.3
        noisy = np.clip(noisy, 0, 1)
        
        # 保存
        np.save(f'data/train/clean/{i:04d}.npy', clean)
        np.save(f'data/train/noisy/{i:04d}.npy', noisy)
        
    print(f"生成了 {num_samples} 个样本")

if __name__ == '__main__':
    generate_synthetic_data(num_samples=500)