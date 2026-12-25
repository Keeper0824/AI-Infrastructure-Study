import torch
import torch.nn as nn

device = 'cuda' if torch.cuda.is_available() else 'cpu'

wei=torch.tril(torch.ones(8, 8)).to(device)
print(wei)
wei_average = wei / wei.sum(dim=-1, keepdim=True)
print(wei_average)
# 将mask应用于注意力权重
attn_weights = torch.randn(8, 8).to(device)
print(attn_weights)
attn_weights = attn_weights.masked_fill(wei_average==0, float('-inf'))
print(attn_weights)
attn_weights = nn.functional.softmax(attn_weights, dim=-1)

B,T,C=4,8,32
x=torch.randn(B,T,C).to(device) 
# 计算注意力权重
attn_weights = torch.zeros((T,T),device=device)
tril=torch.tril(torch.ones(T, T)).to(device)
attn_weights = attn_weights.masked_fill(tril==0, float('-inf'))
attn_weights = nn.functional.softmax(attn_weights, dim=-1)
# 计算加权和
x_weighted = torch.matmul(attn_weights, x)
print(x_weighted.shape)  # (B,T,C)
print(attn_weights@x)  # (B,T,C)