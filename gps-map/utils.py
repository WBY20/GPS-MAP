import networkx as nx

import torch
from torch_geometric.nn import Node2Vec

import sys

def train_node2vec():
    ### Node2Vec
    model = Node2Vec(
        edge_index,
        embedding_dim=256,
        walk_length=50,
        context_size=5,
        walks_per_node=200,
        num_negative_samples=1,
        p=1.0,
        q=1.0,
        sparse=True,
    ).to(device)

    optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=0.01)

    num_workers = 4 if sys.platform == 'linux' else 0
    loader = model.loader(batch_size=128, shuffle=True, num_workers=num_workers)

    def train():
        model.train()
        total_loss = 0
        for pos_rw, neg_rw in loader:
            optimizer.zero_grad()
            loss = model.loss(pos_rw.to(device), neg_rw.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        return total_loss / len(loader)

def biobert_embedding():
    ### BioBERT
    model_name = 'biobert-base-cased-v1.2'
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertModel.from_pretrained(model_name)

    # 步骤3: 对每个文本进行特征嵌入
    embeddings = {}
    for cui, text in description.items():
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
        outputs = model(**inputs)
        # 取CLS标记的输出作为整个句子的嵌入
        embeddings[cui] = outputs.last_hidden_state[:,0,:].detach()