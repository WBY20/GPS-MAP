import os
import time
import random
import numpy as np
import pandas as pd

from . import models

import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader, random_split
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

def evaluate(gene_feature_dim, disease_feature_dim, output_dim, mlp_hidden_dim, proj_dim, num_heads, num_classes, dropout, train_loader, val_loader, device):
    # 初始化模型
    model = models.GPS_MAP(gene_feature_dim, disease_feature_dim, output_dim, mlp_hidden_dim, proj_dim, num_heads, num_classes, dropout)
    # 创建优化器和损失函数
    criterion = nn.BCEWithLogitsLoss()
    model.load_state_dict(torch.load('xxx'))

    test_loss = 0.0
    all_probs = []
    all_preds = []
    all_labels = []
    model.eval()
    with torch.no_grad():
        for batch, (gene_features, disease_features, labels) in enumerate(test_loader):
            gene_features, disease_features, labels = gene_features.to(device), disease_features.to(device), labels.to(device)
            outputs = model(gene_features, disease_features)
            labels = labels.to(dtype=torch.float) # 设置其和outputs一个数据类型（float32）
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            probs = F.softmax(outputs, dim=1)
            labels = torch.argmax(labels, 1)
            all_probs.append(probs.detach().cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            progress = (batch + 1) / len(test_loader)
            bar_length = 30  # 自定义进度条长度
            block = int(round(bar_length * progress))
            progress_bar = "[" + "=" * block + " " * (bar_length - block) + "]"
            # 打印进度条
            print(f"\rTest progress: {progress_bar} {progress*100:.2f}%", end='')

    test_loss /= len(test_loader)
    all_probs_np = np.concatenate(all_probs, axis=0)
    test_acc = accuracy_score(all_labels, all_preds)
    test_precision = precision_score(all_labels, all_preds, average='weighted')
    test_f1 = f1_score(all_labels, all_preds, average='weighted')
    test_auc = roc_auc_score(all_labels, all_probs_np[:, 1])
    test_aupr = average_precision_score(all_labels, all_probs_np[:, 1])
    test_recall = recall_score(all_labels, all_preds, average='weighted')
    # 输出分类报告
    report = classification_report(all_labels, all_preds, digits=4)

    print(f"\nEpoch {epoch + 1}, test_loss: {test_loss:.4f}, test_f1: {test_f1:.4f}, test_auc: {test_auc:.4f}, test_recall: {test_recall:.4f}, test_acc: {test_acc:.4f}, test_precision: {test_precision:.4f}")
    print(f"AUC = {test_auc}, ROC = {test_aupr}")
    print(report)