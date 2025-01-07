import os
import time
import random
import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader, random_split

import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

class GPS_MAP(nn.Module):
    def __init__(self, gene_feature_dim, disease_feature_dim, output_dim, mlp_hidden_dim, proj_dim, num_heads=8, num_classes=2, dropout=0.1):
        super(GPS_MAP, self).__init__()
        self.num_heads = num_heads
        # self.feature_dim = feature_dim
        self.proj_dim = proj_dim

        # 为基因和疾病特征创建线性投影层
        self.gene_query = nn.Linear(gene_feature_dim, proj_dim * num_heads, bias=False)
        self.gene_key = nn.Linear(disease_feature_dim, proj_dim * num_heads, bias=False)
        self.gene_value = nn.Linear(disease_feature_dim, proj_dim * num_heads, bias=False)
        self.disease_query = nn.Linear(disease_feature_dim, proj_dim * num_heads, bias=False)
        self.disease_key = nn.Linear(gene_feature_dim, proj_dim * num_heads, bias=False)
        self.disease_value = nn.Linear(gene_feature_dim, proj_dim * num_heads, bias=False)

        # 最终输出层
        self.final_linear = nn.Linear(proj_dim * num_heads, output_dim)
        self.bn0 = nn.BatchNorm1d(output_dim * 2)
        self.fc1 = nn.Linear(output_dim * 2, mlp_hidden_dim)
        self.bn1 = nn.BatchNorm1d(mlp_hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(mlp_hidden_dim, num_classes)

    def forward(self, gene_features, disease_features):
        batch_size = gene_features.size(0)
        
        # 投影基因和疾病特征
        gene_query = self.gene_query(gene_features).view(batch_size, -1, self.num_heads, self.proj_dim).transpose(1, 2)
        gene_key = self.gene_key(disease_features).view(batch_size, -1, self.num_heads, self.proj_dim).transpose(1, 2)
        gene_value = self.gene_value(disease_features).view(batch_size, -1, self.num_heads, self.proj_dim).transpose(1, 2)
        disease_query = self.disease_query(disease_features).view(batch_size, -1, self.num_heads, self.proj_dim).transpose(1, 2)
        disease_key = self.disease_key(gene_features).view(batch_size, -1, self.num_heads, self.proj_dim).transpose(1, 2)
        disease_value = self.disease_value(gene_features).view(batch_size, -1, self.num_heads, self.proj_dim).transpose(1, 2)
        
        # 计算注意力分数
        gene_scores = torch.matmul(gene_query, gene_key.transpose(-2, -1)) / self.proj_dim ** 0.5
        disease_scores = torch.matmul(disease_query, disease_key.transpose(-2, -1)) / self.proj_dim ** 0.5

        # 应用softmax
        gene_weights = F.softmax(gene_scores, dim=-1)
        disease_weights = F.softmax(disease_scores, dim=-1)

        # 计算加权的value
        gene_out = torch.matmul(gene_weights, gene_value).transpose(1, 2).contiguous().view(batch_size, self.num_heads * self.proj_dim)
        disease_out = torch.matmul(disease_weights, disease_value).transpose(1, 2).contiguous().view(batch_size, self.num_heads * self.proj_dim)

        # 结合所有头的结果
        gene_output = self.final_linear(gene_out)
        disease_output = self.final_linear(disease_out)

        # Concatenate features
        combined_features = torch.cat((gene_output, disease_output), dim=1)
        
        # MLP
        output = F.relu(self.bn0(combined_features))
        output = self.dropout(output)
        output = F.relu(self.bn1(self.fc1(output)))
        output = self.dropout(output)
        output = self.fc2(output)
        
        return output
    
class OCC_Autoencoder(nn.Module):
    def __init__(self, gene_feature_dim, disease_feature_dim, output_dim, mlp_hidden_dim1, mlp_hidden_dim2, proj_dim, num_heads=8, num_classes=2, dropout=0.1):
        super(OCC_Autoencoder, self).__init__()
        self.num_heads = num_heads
        # self.feature_dim = feature_dim
        self.proj_dim = proj_dim

        # 为基因和疾病特征创建线性投影层
        self.gene_query = nn.Linear(gene_feature_dim, proj_dim * num_heads)
        self.gene_key = nn.Linear(disease_feature_dim, proj_dim * num_heads)
        self.gene_value = nn.Linear(disease_feature_dim, proj_dim * num_heads)
        self.disease_query = nn.Linear(disease_feature_dim, proj_dim * num_heads)
        self.disease_key = nn.Linear(gene_feature_dim, proj_dim * num_heads)
        self.disease_value = nn.Linear(gene_feature_dim, proj_dim * num_heads)
        self.final_linear = nn.Linear(proj_dim * num_heads, output_dim)
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(output_dim * 2, mlp_hidden_dim1), # Latent representation
            nn.BatchNorm1d(mlp_hidden_dim1),
            nn.ReLU(),
            # nn.Dropout(dropout)
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(mlp_hidden_dim1, mlp_hidden_dim2),
            nn.BatchNorm1d(mlp_hidden_dim2),
            nn.ReLU(),
            # nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim2, gene_feature_dim + disease_feature_dim) # Output the same size as input
        )

    def forward(self, gene_features, disease_features):
        batch_size = gene_features.size(0)
        
        # 投影基因和疾病特征
        gene_query = self.gene_query(gene_features).view(batch_size, -1, self.num_heads, self.proj_dim).transpose(1, 2)
        gene_key = self.gene_key(disease_features).view(batch_size, -1, self.num_heads, self.proj_dim).transpose(1, 2)
        gene_value = self.gene_value(disease_features).view(batch_size, -1, self.num_heads, self.proj_dim).transpose(1, 2)
        disease_query = self.disease_query(disease_features).view(batch_size, -1, self.num_heads, self.proj_dim).transpose(1, 2)
        disease_key = self.disease_key(gene_features).view(batch_size, -1, self.num_heads, self.proj_dim).transpose(1, 2)
        disease_value = self.disease_value(gene_features).view(batch_size, -1, self.num_heads, self.proj_dim).transpose(1, 2)
        
        # 计算注意力分数
        gene_scores = torch.matmul(gene_query, gene_key.transpose(-2, -1)) / self.proj_dim ** 0.5
        disease_scores = torch.matmul(disease_query, disease_key.transpose(-2, -1)) / self.proj_dim ** 0.5

        # 应用softmax
        gene_weights = F.softmax(gene_scores, dim=-1)
        disease_weights = F.softmax(disease_scores, dim=-1)

        # 计算加权的value
        gene_out = torch.matmul(gene_weights, gene_value).transpose(1, 2).contiguous().view(batch_size, -1)
        disease_out = torch.matmul(disease_weights, disease_value).transpose(1, 2).contiguous().view(batch_size, -1)

        # 结合所有头的结果
        gene_output = self.final_linear(gene_out)
        disease_output = self.final_linear(disease_out)

        # Concatenate features
        combined_features = torch.cat((gene_output, disease_output), dim=1)

        #Encoder--Decoder
        output = self.encoder(combined_features)
        output = self.decoder(output)
        
        return output