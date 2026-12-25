import os
import torch
import torch.nn as nn

device='cuda' if torch.cuda.is_available() else 'cpu'
batch_size=32
block_size = 8  # 可以调整上下文长度
max_iters = 10000
eval_interval = 1000
eval_iters = 200


with open(os.path.join(os.path.dirname(__file__), "input.txt"), "r", encoding="utf-8") as f:
    data = f.read()

print(f"length of dataset in characters: {len(data)}")
print(data[:1000])

# 创建可识别字符
characters = sorted(list(set(data)))
vocab_size = len(characters)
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

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # 每个令牌直接映射到下一个令牌的预测
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx和targets都是 (B,T)的张量，其中B是批量大小，T是上下文长度
        logits = self.token_embedding_table(idx)  # (B,T,C)，C是类别数（vocab_size）
        B,T,C = logits.shape
        if targets is None:
            loss = None
        else:
            logits=logits.view(B*T,C)  # (B*T,C)
            targets=targets.view(B*T)  # (B*T)
            loss = nn.functional.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, idx, max_tokens):
        for _ in range(max_tokens):
            logits,loss = self(idx)
            logits = logits[:, -1, :]  # 取最后一个时间步的logits
            probs = nn.functional.softmax(logits, dim=-1)  # (B,C)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B,1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

model = BigramLanguageModel(vocab_size).to(device)
logits,loss = model(x, y)
print(logits.shape)  # (B,T,C)
# print(loss) 
# print(decode(model.generate(idx=torch.zeros((1,1), dtype=torch.long), max_tokens=100)[0].tolist()))  # 从一个起始令牌生成文本

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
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





