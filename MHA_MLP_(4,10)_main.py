import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import pandas as pd
from torch.optim.lr_scheduler import LambdaLR
import math
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from tensorboardX import SummaryWriter
import logging
import os
from datetime import datetime
import torch.nn.functional as F

# 1. 设置日志记录
def setup_logger(log_dir):
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    log_file = os.path.join(log_dir, f'training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger()

# 2. 数据集定义
class CustomDataset(Dataset):
    def __init__(self, data):
        self.features = torch.tensor(data[:, :-1], dtype=torch.float32)
        self.labels = torch.tensor(data[:, -1], dtype=torch.long)
        self.features = self.features.unsqueeze(1)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

# 3. 多头注意力机制
class MultiHeadAttention(nn.Module):
    def __init__(self, feature_dim, num_heads):
        super(MultiHeadAttention, self).__init__()
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        assert self.head_dim * num_heads == feature_dim, "feature_dim must be divisible by num_heads"
        
        self.qkv = nn.Linear(feature_dim, 3 * feature_dim)
        self.proj = nn.Linear(feature_dim, feature_dim)
        self.dropout = nn.Dropout(0.1)
        self.scale = self.head_dim ** -0.5

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x

# 4. 模型定义 - 四层神经网络
class FourLayerNeuralNetwork(nn.Module):
    def __init__(self, feature_dim, num_heads, num_classes):
        super(FourLayerNeuralNetwork, self).__init__()
        self.attention = MultiHeadAttention(feature_dim, num_heads)
        self.layer_norm1 = nn.LayerNorm(feature_dim)
        self.fc1 = nn.Linear(feature_dim, 512)
        self.layer_norm2 = nn.LayerNorm(512)
        self.fc2 = nn.Linear(512, 256)
        self.layer_norm3 = nn.LayerNorm(256)
        self.fc3 = nn.Linear(256,128)
        self.layer_norm4 = nn.LayerNorm(128)
        self.fc4 = nn.Linear(128, 64)
        self.layer_norm5 = nn.LayerNorm(64)
        self.relu = nn.LeakyReLU()
        self.dropout1 = nn.Dropout(0.3)
        self.dropout2 = nn.Dropout(0.3)
        self.dropout3 = nn.Dropout(0.3)
        self.dropout4 = nn.Dropout(0.3)
        self.classifier = nn.Linear(64, num_classes)
    
    def forward(self, x):
        # 多头注意力
        att_out = self.attention(x)
        x = self.layer_norm1(att_out + x)  # 残差连接
        
        # 取最后一个时间步
        x = x.squeeze(1)
        
        # 第一层
        x = self.fc1(x)
        x = self.layer_norm2(x)
        x = self.relu(x)
        x = self.dropout1(x)
        
        # 第二层
        x = self.fc2(x)
        x = self.layer_norm3(x)
        x = self.relu(x)
        x = self.dropout2(x)
        
        # 第三层
        x = self.fc3(x)
        x = self.layer_norm4(x)
        x = self.relu(x)
        x = self.dropout3(x)
        
        # 第四层
        x = self.fc4(x)
        x = self.layer_norm5(x)
        x = self.relu(x)
        x = self.dropout4(x)
        
        # 分类
        x = self.classifier(x)
        return x

# 5. 混淆矩阵绘制函数
def plot_confusion_matrix(y_true, y_pred, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(save_path)
    plt.close()

# 6. 数据加载
def load_data(file_path, test_size=0.2, random_state=42):
    data = pd.read_csv(file_path, header=None).values
    train_data, test_data = train_test_split(data, test_size=test_size, random_state=random_state)
    return train_data, test_data

# 7. 权重初始化
def initialize_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)

# 8. 早停类
class EarlyStopping:
    def __init__(self, patience=7, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        return self.early_stop

# 9. 训练与评估
def train_and_evaluate(train_data, test_data, feature_dim, num_heads, num_classes, 
                      batch_size=32, epochs=50, lr=1e-3, experiment_name="experiment"):
    # 创建必要的目录
    base_dir = f"runs/{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    model_dir = os.path.join(base_dir, "models")
    log_dir = os.path.join(base_dir, "logs")
    
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    # 设置日志和TensorBoard
    logger = setup_logger(log_dir)
    writer = SummaryWriter(log_dir)
    
    # 记录实验配置
    logger.info(f"Experiment Configuration:")
    logger.info(f"Feature Dimension: {feature_dim}")
    logger.info(f"Number of Heads: {num_heads}")
    logger.info(f"Number of Classes: {num_classes}")
    logger.info(f"Batch Size: {batch_size}")
    logger.info(f"Learning Rate: {lr}")
    logger.info(f"Max Epochs: {epochs}")

    # 数据加载器
    train_dataset = CustomDataset(train_data)
    test_dataset = CustomDataset(test_data)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # 模型初始化
    model = FourLayerNeuralNetwork(feature_dim, num_heads, num_classes)
    model.apply(initialize_weights)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)
    early_stopping = EarlyStopping(patience=10, min_delta=1e-4)

    # 记录最佳模型
    best_val_accuracy = 0.0
    best_model_path = os.path.join(model_dir, "best_model.pth")

    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (features, labels) in enumerate(train_loader):
            features, labels = features.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

            if batch_idx % 50 == 0:
                logger.info(f'Epoch: {epoch+1}/{epochs} | Batch: {batch_idx}/{len(train_loader)} | '
                          f'Loss: {loss.item():.4f}')

        # 验证阶段
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        y_true, y_pred = [], []
        
        with torch.no_grad():
            for features, labels in test_loader:
                features, labels = features.to(device), labels.to(device)
                outputs = model(features)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                
                y_true.extend(labels.cpu().numpy())
                y_pred.extend(predicted.cpu().numpy())

        # 计算指标
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(test_loader)
        train_accuracy = 100. * train_correct / train_total
        val_accuracy = 100. * val_correct / val_total

        # 更新学习率
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        # 记录到TensorBoard
        writer.add_scalar('Loss/train', avg_train_loss, epoch)
        writer.add_scalar('Loss/val', avg_val_loss, epoch)
        writer.add_scalar('Accuracy/train', train_accuracy, epoch)
        writer.add_scalar('Accuracy/val', val_accuracy, epoch)
        writer.add_scalar('Learning_rate', current_lr, epoch)

        # 记录到日志
        logger.info(f'\nEpoch {epoch+1}/{epochs}:')
        logger.info(f'Train Loss: {avg_train_loss:.4f} | Train Accuracy: {train_accuracy:.2f}%')
        logger.info(f'Val Loss: {avg_val_loss:.4f} | Val Accuracy: {val_accuracy:.2f}%')
        logger.info(f'Learning Rate: {current_lr}')

        # 保存最佳模型
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_accuracy': val_accuracy,
                'val_loss': avg_val_loss,
            }, best_model_path)
            logger.info(f'New best model saved with validation accuracy: {val_accuracy:.2f}%')

        # 每10个epoch画一次混淆矩阵
        if (epoch + 1) % 10 == 0:
            cm_path = os.path.join(log_dir, f'confusion_matrix_epoch_{epoch+1}.png')
            plot_confusion_matrix(y_true, y_pred, cm_path)
            writer.add_figure('Confusion Matrix', plt.gcf(), epoch)

        # 早停检查
        if early_stopping(avg_val_loss) and epoch > 200:
            logger.info("Early stopping triggered")
            break

    # 训练结束，进行最终评估
    logger.info("\nTraining completed. Loading best model for final evaluation...")
    
    # 加载最佳模型
    checkpoint = torch.load(best_model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 最终评估
    final_y_true, final_y_pred = [], []
    with torch.no_grad():
        for features, labels in test_loader:
            features, labels = features.to(device), labels.to(device)
            outputs = model(features)
            _, predicted = outputs.max(1)
            final_y_true.extend(labels.cpu().numpy())
            final_y_pred.extend(predicted.cpu().numpy())

    # 保存最终的分类报告
    class_report = classification_report(final_y_true, final_y_pred)
    logger.info("\nFinal Classification Report:")
    logger.info(f"\n{class_report}")
    
    with open(os.path.join(log_dir, 'final_classification_report.txt'), 'w') as f:
        f.write(class_report)

    # 绘制最终的混淆矩阵
    final_cm_path = os.path.join(log_dir, 'final_confusion_matrix.png')
    plot_confusion_matrix(final_y_true, final_y_pred, final_cm_path)

    writer.close()
    logger.info(f"All results have been saved to {base_dir}")

# 10. 主函数
if __name__ == "__main__":
    # 设置随机种子
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    np.random.seed(42)
    
    # 加载数据
    file_path = r"./data/result(758)_label.csv"
    train_data, test_data = load_data(file_path)

    # 模型参数
    feature_dim = 10
    
    num_classes = 3

    # 训练模型
    num_heads = 10
    train_and_evaluate(
        train_data, 
        test_data, 
        feature_dim, 
        num_heads, 
        num_classes,
        batch_size=512,
        epochs=500,
        lr=1e-3,
        experiment_name="FourLayer_{}head".format(num_heads)
    )