import torch
import torch.nn as nn

device = 'cuda' if torch.cuda.is_available() else 'cpu'
x=torch.randn(4,8,32)  # (B,T,C)
head_size=16
# 计算注意力权重
query=nn.Linear(32, head_size, bias=False)  # (B,T,head_size)
key=nn.Linear(32, head_size, bias=False)  # (B,T,head_size)
value=nn.Linear(32, head_size, bias=False)  # (B,T,head_size)
q=query(x)
k=key(x)
v=value(x)
wei=q @ k.transpose(-2,-1)*(head_size**-0.5)  # (B,T,T)
tril=torch.tril(torch.ones(8,8))
wei=wei.masked_fill(tril==0,float('-inf'))
attn=nn.functional.softmax(wei, dim=-1)  # (B,T,T)
out=attn @ v  # (B,T,head_size)
print(out.shape)  # (B,T,head_size)