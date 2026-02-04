# train.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import glob
from tqdm import tqdm
from MiniUNet import MiniUNet  # 注意：从文件名导入类

class DenoiseDataset(Dataset):
    def __init__(self, data_dir='data/train'):
        self.clean_files = sorted(glob.glob(f'{data_dir}/clean/*.npy'))
        self.noisy_files = sorted(glob.glob(f'{data_dir}/noisy/*.npy'))
        
    def __len__(self):
        return len(self.clean_files)
    
    def __getitem__(self, idx):
        clean = np.load(self.clean_files[idx]).astype(np.float32)
        noisy = np.load(self.noisy_files[idx]).astype(np.float32)
        
        # 增加通道维度 [H,W] -> [1,H,W]
        clean = torch.from_numpy(clean).unsqueeze(0)
        noisy = torch.from_numpy(noisy).unsqueeze(0)
        
        return noisy, clean

def train():
    # 设备选择（轻薄本用CPU即可）
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 数据加载
    dataset = DenoiseDataset()
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)
    
    # 模型
    model = MiniUNet().to(device)
    criterion = nn.MSELoss()  # 均方误差损失
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    # 训练循环
    num_epochs = 50
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        
        for noisy, clean in tqdm(dataloader, desc=f'Epoch {epoch+1}/{num_epochs}'):
            noisy, clean = noisy.to(device), clean.to(device)
            
            # 前向传播
            outputs = model(noisy)
            loss = criterion(outputs, clean)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(dataloader)
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}')
        
        # 每10个epoch保存一次
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), f'unet_epoch_{epoch+1}.pth')
    
    print("训练完成！")
    return model

if __name__ == '__main__':
    train()