# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F


#2026.01.21 理解

class MiniUNet(nn.Module):# nn.Module是所有PyTorch神经网络的基类，它提供了神经网络需要的所有基础功能
     #MiniUNet 我取的名字   #   模块化设计，可组合

    """最小化的U-Net，专为轻薄本设计"""
    def __init__(self, in_channels=1, out_channels=1):# 能运行，但所有Python程序员都用self，这是约定！
    # self: 这个MiniUNet实例自己（再看一次才懂呵呵呵呵）
    # in_channels: 输入图像通道数（默认1，灰度图）
    # out_channels: 输出图像通道数（默认1，去噪输出）


        super().__init__() # 先初始化父类- 继承父类能力   nn.Module的__init__里有很多初始化工作
        #为什么是 super？
        #"先把我爸（nn.Module）的那套系统 setup 好，我再添加自己的东西。"


        # 编码器（下采样）///enc 是encoder
        self.enc1 = self.conv_block(in_channels, 16) #enc1 是第一编码层的意思 （1，16）
        #为什么没有下采样的代码 
        #因为 下采样在forward中用F.max_pool2d实现
        self.enc2 = self.conv_block(16, 32)  #enc2 同理 是第二层编码层 （in通道数， out通道数）
        
        # 瓶颈
        self.bottleneck = self.conv_block(32, 64)  # 瓶颈层，信息最密集的核心层
        
        # 解码器（上采样） ///dec 是decoder
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        #kernal_size 2×2的尺寸
        # "用2×2的核，步长为2，把特征图尺寸翻倍"
        self.dec2 = self.conv_block(64, 32)  # 32*2
        
        self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        #为什么U-Net选择ConvTranspose2d？
        # 可学习：能适应不同的数据分布
        #尺寸精确：可以精确控制输出尺寸
        #与卷积对称：编码器用Conv2d，解码器用ConvTranspose2d，很对称



        self.dec1 = self.conv_block(32, 16)  # 16*2
        
        # 输出层
        self.out = nn.Conv2d(16, out_channels, kernel_size=1)
  
    def conv_block(self, in_ch, out_ch): #ch channel
       #"特征提取单元"
       # block块
       

       # """两个卷积层 + ReLU"""
        return nn.Sequential(  # Sequential: 顺序执行这些层
        # ⭐ 第一层卷积：通道变换 + 特征提取
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        #padding=1 默认填0
            nn.ReLU(inplace=True),
        # ReLU: 把负数变0，正数不变，增加非线性
        # inplace=True: 原地操作，节省内存
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # 1 编码
        e1 = self.enc1(x)  # [B, 16, H, W]
        e2 = self.enc2(F.max_pool2d(e1, 2))  # [B, 32, H/2, W/2]
     
        # e1: 第一层编码器输出，提取基础特征（边缘、纹理）
        # F.max_pool2d(e1, 2): 2×2最大池化，下采样（尺寸减半）
        # self.enc2: 在降分辨率后的特征上提取更抽象的特征
        
        # 2 瓶颈（最深处）
        b = self.bottleneck(F.max_pool2d(e2, 2))  # [B, 64, H/4, W/4]
         # 再次下采样，到最小分辨率，提取最核心的特征


        # 3 解码 # 第一次上采样，恢复到e2的尺寸
        d2 = self.up2(b)  # [B, 32, H/2, W/2]
        d2 = torch.cat([d2, e2], dim=1)  # 跳跃连接
        # ⭐ 跳跃连接：把编码器e2的特征和解码器d2的特征拼接
        # dim=1: 在通道维度拼接（不是批量或空间维度）
        # 现在有64个通道：32(d2) + 32(e2)

        d2 = self.dec2(d2)
        # 处理拼接后的特征
        
        d1 = self.up1(d2)  # [B, 16, H, W]
         # 第二次上采样，恢复到e1的尺寸
        d1 = torch.cat([d1, e1], dim=1)  # 跳跃连接
         # ⭐ 跳跃连接：把编码器e1的特征和解码器d1的特征拼接
         # 现在有32个通道：16(d1) + 16(e1)
        d1 = self.dec1(d1)
         # 处理拼接后的特征
         # 4 输出层
        return torch.sigmoid(self.out(d1))  # 输出0-1之间
         ## 去噪任务中，像素值应该在0-1之间
         # sigmoid函数：把任何值映射到(0, 1)


def test_model():
    """测试模型尺寸"""
     # 1. 创建一个MiniUNet实例;创建所有层（enc1, enc2, bottleneck, up2, dec2, up1, dec1, out）
     # ; 随机初始化所有参数

    model = MiniUNet()
     # 2. 创建一个虚拟输入（模拟真实数据）
    x = torch.randn(1, 1, 64, 64)
     # 3. 运行前向传播（测试模型能否正常工作
    y = model(x)
     # 4. 打印关键信息
    print(f"输入尺寸: {x.shape}")
    print(f"输出尺寸: {y.shape}")
    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")
    # model.parameters(): 返回所有可学习参数（权重和偏置）
    # p.numel(): 返回参数的元素个数（例如：3×3卷积核有9个元素）
    # sum(...): 把所有参数的数量加起来


    # 5. 返回模型（可选）
    return model

if __name__ == '__main__':
    test_model()