import torch
import numpy as np
import pandas as pd
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    f1_score,
    roc_curve,
    auc,
    confusion_matrix,
)
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import datetime
import warnings
import gc

warnings.filterwarnings("ignore", message=".*flash attention*")  # 忽略无关警告

# ==============
# = 配置类设置 =
# ==============
class Config:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 数据路径
    train_path = "ia3_train_features.csv"  # 训练集路径（用户需替换）
    val_path = "ia3_val_features.csv"  # 验证集路径
    test_path = "ia3_test_features.csv"  # 测试集路径
    label_col = "# Label"  # 标签列名
    model_pth = "best_protein_mlp.pth"  # 模型保存路径

    # 模型参数：根据可用设备动态调整
    if not torch.cuda.is_available():
        batch_size = 32
        feature_dim = 640
        hidden_dims = [512, 256]
    elif torch.cuda.get_device_properties(0).total_memory < 8 * (2 ** 30):
        batch_size = 64  # 小显存设置
        feature_dim = 640  # 输入特征维度
        hidden_dims = [512, 256]
    else:
        batch_size = 256  # 大显存设置
        hidden_dims = [1024, 512, 256]

    lr = 1e-4  # 初始学习率
    weight_decay = 1e-4  # 权重衰减
    max_epochs = 150  # 最大训练轮数
    patience = 15  # 早停轮数
    dropout_rate = 0.3  # Dropout概率
    feature_dim = 640

    @classmethod
    def save_model_state(cls, model, valid_auc):
        """保存模型参数及配置"""
        return {
            "state_dict": model.state_dict(),
            "config": {
                "hidden_dims": cls.hidden_dims,
                "dropout_rate": cls.dropout_rate,
                "lr": cls.lr,
            },
            "valid_auc": valid_auc,
        }

    @classmethod
    def load_config(cls, checkpoint):
        """从模型检查点恢复配置参数"""
        config = checkpoint["config"]
        cls.hidden_dims = config["hidden_dims"]
        cls.dropout_rate = config["dropout_rate"]


# ==============
# = 数据加载 =
# ==============
def load_features(path):
    """加载数据并标准化"""
    df = pd.read_csv(path)
    features = df.drop(columns=[Config.label_col]).values
    labels = df[Config.label_col].values

    # Z-Score标准化
    features = (features - features.mean(axis=0)) / features.std(axis=0)

    # 转换为PyTorch张量
    return (
        torch.FloatTensor(features),
        torch.LongTensor(labels)
    )


# 加载数据集（训练集、验证集、测试集）
train_features, train_labels = load_features(Config.train_path)
val_features, val_labels = load_features(Config.val_path)
test_features, test_labels = load_features(Config.test_path)

# 构建数据加载器
train_dataset = TensorDataset(train_features, train_labels)
val_dataset = TensorDataset(val_features, val_labels)
test_dataset = TensorDataset(test_features, test_labels)

train_loader = DataLoader(
    train_dataset,
    batch_size=Config.batch_size,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=Config.batch_size * 2,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=Config.batch_size * 2,
    shuffle=False
)


# ==============
# = 模型定义 =
# ==============
class ProteinMLP(nn.Module):
    """蛋白质特征分类的MLP模型"""

    def __init__(self):
        super().__init__()
        layers = []
        input_dim = Config.feature_dim  # 输入维度为640

        for hidden_dim in Config.hidden_dims:
            # 添加线性层 → 批归一化 → GELU激活 → Dropout
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.Dropout(p=Config.dropout_rate),
            ])
            input_dim = hidden_dim

        # 添加最终分类层
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(input_dim, 2)  # 输出为2分类

    def forward(self, x):
        x = self.layers(x)
        return self.fc(x)


# ==============
# = 训练函数 =
# ==============
def train_model():
    model = ProteinMLP().to(Config.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=Config.lr,
        weight_decay=Config.weight_decay
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",  # 最大化AUC
        factor=0.5,
        patience=10
    )

    criterion = nn.CrossEntropyLoss()
    best_auc = 0.0
    patience_counter = 0

    for epoch in tqdm(range(Config.max_epochs), desc="Training"):
        # 训练阶段
        model.train()
        epoch_loss = 0.0

        for batch in train_loader:
            X, y = batch[0].to(Config.device), batch[1].to(Config.device)
            optimizer.zero_grad()
            outputs = model(X)
            loss = criterion(outputs, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()

        # 验证阶段
        model.eval()
        val_probs, val_labels = [], []

        with torch.no_grad():
            for batch in val_loader:
                X = batch[0].to(Config.device)
                y = batch[1].cpu()
                outputs = model(X)
                val_probs.append(outputs.softmax(dim=1)[:, 1].cpu())
                val_labels.append(y)

        val_labels_all = torch.cat(val_labels).numpy()
        val_probs_all = torch.cat(val_probs).numpy()
        val_auc = roc_auc_score(val_labels_all, val_probs_all)

        scheduler.step(val_auc)  # 根据当前AUC执行学习率调整

        if val_auc > best_auc:
            # 更新最佳模型
            best_auc = val_auc
            torch.save(
                Config.save_model_state(model, best_auc),
                Config.model_pth
            )
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= Config.patience:
                print(f"\nEarly stopping triggered at epoch {epoch + 1}")
                break

    print(f"Best Validation AUC Achieved: {best_auc:.4f}")
    return model


# ==============
# = 模型评估 =
# ==============
def evaluate_model():
    # 加载训练好的模型
    checkpoint = torch.load(Config.model_pth)
    Config.load_config(checkpoint)  # 恢复保存时的配置

    model = ProteinMLP().to(Config.device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    test_probs = []
    test_labels = []

    with torch.no_grad():
        for X, y in test_loader:
            outputs = model(X.to(Config.device)).cpu()
            test_probs.append(outputs.softmax(dim=1)[:, 1])
            test_labels.append(y)

    test_labels = torch.cat(test_labels).numpy()
    test_probs = torch.cat(test_probs).numpy()
    test_preds = (test_probs > 0.5).astype(np.int32)

    # 计算指标
    metrics = {
        "Accuracy": accuracy_score(test_labels, test_preds),
        "Precision": precision_score(test_labels, test_preds),
        "Recall": recall_score(test_labels, test_preds),
        "F1 Score": f1_score(test_labels, test_preds),
        "AUC ROC": roc_auc_score(test_labels, test_probs),
    }

    # 绘制ROC曲线
    fpr, tpr, _ = roc_curve(test_labels, test_probs)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color="navy", linestyle="--")
    plt.title("Receiver Operating Characteristic (ROC) Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.savefig(f"roc_{datetime.datetime.now().strftime('%Y%m%d%H%M')}.png")

    return metrics, confusion_matrix(test_labels, test_preds)


# ==============
# = 主程序 =
# ==============
if __name__ == "__main__":
    start_time = datetime.datetime.now()
    print("Training process started...")

    # 训练模型
    trained_model = train_model()

    # 评估并输出结果
    metrics, cm = evaluate_model()

    print("\n=== Final Test Performances ===")
    for key, value in metrics.items():
        print(f"- {key}: {value:.4f}")

    print(f"\nConfusion Matrix:")
    print(cm)

    end_time = datetime.datetime.now()
    print(f"\nTotal execution time: {(end_time - start_time).seconds} seconds")
