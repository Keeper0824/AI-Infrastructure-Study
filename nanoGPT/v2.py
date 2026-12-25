import os
import torch
import torch.nn as nn

device='cuda' if torch.cuda.is_available() else 'cpu'
vocab_size=65  # 可以调整词汇表大小
learning_rate=3e-4  # 可以调整学习率
batch_size=64
block_size = 256  # 可以调整上下文长度
max_iters = 5000
eval_interval = 200
eval_iters = 50
n_embd = 512  # 可以调整嵌入维度
dropout = 0.2  # 可以调整dropout率
n_layer = 6  # 可以调整Transformer层数
n_heads = 8  # 可以调整注意力头数


with open(os.path.join(os.path.dirname(__file__), "input.txt"), "r", encoding="utf-8") as f:
    data = f.read()

print(f"length of dataset in characters: {len(data)}")
print(data[:1000])

# 创建可识别字符
characters = sorted(list(set(data)))
print("all the unique characters:", "".join(characters))
print(f"vocab size: {vocab_size}")

# 创建字符到索引的映射
stoi = {ch: i for i, ch in enumerate(characters)}
# 创建索引到字符的映射
itos = {i: ch for i, ch in enumerate(characters)}
encode=lambda s: [stoi[c] for c in s]  # 将字符串编码为整数列表
decode=lambda l: "".join([itos[i] for i in l])  # 将整数列表解码为字符串
print(encode("hii there"))
print(decode(encode("hii there")))

tokenized = torch.tensor(encode(data), dtype=torch.long)
print(tokenized.shape, tokenized.dtype)
# print(tokenized[:1000])

n=int(0.9*len(tokenized))  # 90% 用于训练，10% 用于验证
train_data=tokenized[:n]
val_data=tokenized[n:]

print(f"length of train dataset in characters: {len(train_data)}")
print(f"length of validation dataset in characters: {len(val_data)}")

def gen_batch(split):
    data=train_data if split=='train' else val_data
    ix=torch.randint(len(data)-block_size,(batch_size,))
    x=torch.stack([data[i:i+block_size] for i in ix])
    y=torch.stack([data[i+1:i+block_size+1] for i in ix])
    x,y=x.to(device),y.to(device)
    return x,y

@torch.no_grad()
def estimate_loss():
    out={}
    model.eval()
    for split in ['train','val']:
        losses=torch.zeros(eval_iters)
        for k in range(eval_iters):
            X,Y=gen_batch(split)
            logits,loss=model(X,Y)
            losses[k]=loss.item()
        out[split]=losses.mean()
    model.train()
    return out

x,y=gen_batch('train')

for i in range(batch_size):
    for j in range(block_size):
        context=x[i][:j+1].tolist()
        target=y[i][j]
        print(f"when input is {context}, the target: {target}")

# ATTENTION
class SelfAttention(nn.Module):
    def __init__(self,head_size):
        super().__init__()
        self.head_size=head_size
        self.query=nn.Linear(n_embd, head_size, bias=False)
        self.key=nn.Linear(n_embd, head_size, bias=False)
        self.value=nn.Linear(n_embd, head_size, bias=False)
        self.dropout=nn.Dropout(dropout)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self,x):
        B,T,C=x.shape
        q=self.query(x)  # (B,T,head_size)
        k=self.key(x)  # (B,T,head_size)
        v=self.value(x)  # (B,T,head_size)
        wei=q @ k.transpose(-2,-1)*(self.head_size**-0.5)  # (B,T,T)
        wei=wei.masked_fill(self.tril[:T,:T]==0,float('-inf'))
        attn=nn.functional.softmax(wei, dim=-1)  # (B,T,T)
        attn=self.dropout(attn)
        out=attn @ v  # (B,T,head_size)

        return out

class MultiHeadAttention(nn.Module):
    def __init__(self,num_heads,head_size):
        super().__init__()
        self.heads=nn.ModuleList([SelfAttention(head_size) for _ in range(num_heads)])
        self.proj=nn.Linear(num_heads*head_size, n_embd) # 用来整合
        self.dropout=nn.Dropout(dropout)
    def forward(self,x):
        return self.dropout(self.proj(torch.cat([h(x) for h in self.heads], dim=-1)))

class FeedForward(nn.Module):
    def __init__(self,n_embd):
        super().__init__()
        self.net=nn.Sequential(
            nn.Linear(n_embd, 4*n_embd),
            nn.ReLU(),
            nn.Linear(4*n_embd, n_embd),
            nn.Dropout(dropout)
        )
    def forward(self,x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self,n_embd,num_heads):
        super().__init__()
        head_size=n_embd//num_heads
        self.sa=MultiHeadAttention(num_heads, head_size)
        self.ffwd=FeedForward(n_embd)
        self.ln1=nn.LayerNorm(n_embd)
        self.ln2=nn.LayerNorm(n_embd)

    def forward(self,x):
        x=x+self.sa(self.ln1(x))
        x=x+self.ffwd(self.ln2(x))
        return x
    
class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 每个令牌直接映射到下一个令牌的预测
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.positional_embedding_table = nn.Embedding(block_size, n_embd)  # 位置嵌入
        self.blocks=nn.ModuleList([Block(n_embd, num_heads=n_heads) for _ in range(n_layer)]) 
        # self.mha=MultiHeadAttention(num_heads=4, head_size=n_embd//4)  # 多头注意力层
        # self.ffwd=FeedForward(n_embd)  # 前馈网络
        self.layer_norm=nn.LayerNorm(n_embd)  # 层归一化
        self.lm_embd=nn.Linear(n_embd, vocab_size)  # 语言模型嵌入

    def forward(self, idx, targets=None):
        # idx和targets都是 (B,T)的张量，其中B是批量大小，T是上下文长度
        # logits = self.token_embedding_table(idx)  # (B,T,C)，C是类别数（vocab_size）
        B,T=idx.shape
        tok_embd = self.token_embedding_table(idx)  # (B,T,C)
        pos_embd = self.positional_embedding_table(torch.arange(T, device=device))  # (T,C)
        logits = tok_embd + pos_embd  # (B,T,C)
        # logits = self.sa_head(logits)
        for block in self.blocks:
            logits = block(logits)
        # logits = self.mha(logits)
        # logits = self.ffwd(logits)
        logits = self.layer_norm(logits)
        logits = self.lm_embd(logits)  # (B,T,vocab_size)
        B,T,C = logits.shape
        if targets is None:
            loss = None
        else:
            logits=logits.view(B*T,C)  # (B*T,C)
            targets=targets.view(B*T)  # (B*T)
            loss = nn.functional.cross_entropy(logits, targets)
        return logits, loss
    
    @torch.no_grad()
    def generate(self, idx, max_tokens):
        for _ in range(max_tokens):
            idx_cond = idx[:, -block_size:]  # 保留最后block_size个令牌作为上下文
            logits, loss = self(idx_cond)
            # logits,loss = self(idx)
            logits = logits[:, -1, :]  # 取最后一个时间步的logits
            probs = nn.functional.softmax(logits, dim=-1)  # (B,C)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B,1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

model = BigramLanguageModel().to(device)
# logits,loss = model(x, y)
# print(logits.shape)  # (B,T,C)
# print(loss) 
# print(decode(model.generate(idx=torch.zeros((1,1), dtype=torch.long), max_tokens=100)[0].tolist()))  # 从一个起始令牌生成文本

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
for iter in range(max_iters):
    if iter % eval_interval == 0:
        losses=estimate_loss()
        print(f"Step: {iter} train_loss:{losses['train']} val_loss:{losses['val']}")
    x,y=gen_batch('train')
    logits,loss=model(x,y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

idx = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(model.generate(idx, max_tokens=10000)[0].tolist()))  # 从一个起始令牌生成文本




