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


def train(gene_feature_dim, disease_feature_dim, output_dim, mlp_hidden_dim, proj_dim, num_heads, num_classes, dropout, train_loader, val_loader, device):
    # 初始化模型
    model = models.GPS_MAP(gene_feature_dim, disease_feature_dim, output_dim, mlp_hidden_dim, proj_dim, num_heads, num_classes, dropout)
    # 创建优化器和损失函数
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)

    n_epochs = 20
        
    for epoch in range(n_epochs):
        train_loss = 0.0
        all_probs = []
        all_preds = []
        all_labels = []
        model.train()
        for batch, (gene_features, disease_features, labels) in enumerate(train_loader):
            gene_features, disease_features, labels = gene_features.to(device), disease_features.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(gene_features, disease_features)
            labels = labels.to(dtype=torch.float) # 设置其和outputs一个数据类型（float32）
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            probs = F.softmax(outputs, dim=1)
            labels = torch.argmax(labels, 1)
            all_probs.append(probs.detach().cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        # 应该除以数据集所含batch数量
        train_loss /= len(train_loader)
        all_probs_np = np.concatenate(all_probs, axis=0)
        train_acc = accuracy_score(all_labels, all_preds)
        train_precision = precision_score(all_labels, all_preds, average='weighted')
        train_f1 = f1_score(all_labels, all_preds, average='weighted')
        train_auc = roc_auc_score(all_labels, all_probs_np[:, 1])
        train_recall = recall_score(all_labels, all_preds, average='weighted')
        train_metrics = {
            'acc': train_acc,
            'precision': train_precision,
            'recall': train_recall,
            'f1': train_f1,
            'auc': train_auc
        }
        print(f"Epoch {epoch + 1}, train_loss: {train_loss:.4f}, train_f1: {train_f1:.4f}, train_auc: {train_auc:.4f}, train_recall: {train_recall:.4f}, train_acc: {train_acc:.4f}, train_precision: {train_precision:.4f}")

        val_loss = 0.0
        all_probs = []
        all_preds = []
        all_labels = []
        model.eval()
        with torch.no_grad():
            for batch, (gene_features, disease_features, labels) in enumerate(val_loader):
                gene_features, disease_features, labels = gene_features.to(device), disease_features.to(device), labels.to(device)
                outputs = model(gene_features, disease_features)
                labels = labels.to(dtype=torch.float) # 设置其和outputs一个数据类型（float32）
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                probs = F.softmax(outputs, dim=1)
                labels = torch.argmax(labels, 1)
                all_probs.append(probs.detach().cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        val_loss /= len(val_loader)
        all_probs_np = np.concatenate(all_probs, axis=0)
        val_acc = accuracy_score(all_labels, all_preds)
        val_precision = precision_score(all_labels, all_preds, average='weighted')
        val_f1 = f1_score(all_labels, all_preds, average='weighted')
        val_auc = roc_auc_score(all_labels, all_probs_np[:, 1])
        val_recall = recall_score(all_labels, all_preds, average='weighted')
        val_metrics = {
            'acc': val_acc,
            'precision': val_precision,
            'recall': val_recall,
            'f1': val_f1,
            'auc': val_auc
        }
        print(f"Epoch {epoch + 1}, val_loss: {val_loss:.4f},   val_f1: {val_f1:.4f},   val_auc: {val_auc:.4f},   val_recall: {val_recall:.4f},   val_acc: {val_acc:.4f},   val_precision: {val_precision:.4f}")