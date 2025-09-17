import torch
import torch.nn as nn
from torch.nn import functional as F
from tokenizers import ByteLevelBPETokenizer
import os

# A BPE tokenizer is trained on the Shakespeare dataset
if not os.path.exists("shakespeare-tokenizer-vocab.json"):
    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(["input.txt"], vocab_size=5000, min_frequency=2)
    tokenizer.save_model(".", "shakespeare-tokenizer")
else:
    tokenizer = ByteLevelBPETokenizer(
        "shakespeare-tokenizer-vocab.json",
        "shakespeare-tokenizer-merges.txt"
    )

# read the data set
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

# obtain the ids for the data set
ids = tokenizer.encode(text).ids
data = torch.tensor(ids, dtype=torch.long)

# split the data into training and the validiation set
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# obtain the token from the ids
vocab_size = tokenizer.get_vocab_size()
stoi = tokenizer.get_vocab()            
itos = {i: t for t, i in stoi.items()}   

encode = lambda s: tokenizer.encode(s).ids
decode = lambda l: tokenizer.decode(l)

batch_size = 16 
block_size = 32
max_iters = 100000
eval_interval = 100
learning_rate = 1e-3
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 100
n_embd = 64
n_head = 3#4
n_layer = 3
dropout = 0.0
# ------------

torch.manual_seed(1337)

# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# data loading
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class Head(nn.Module):
    """ one head of self-attention """

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        
        # Freeze key and value
        for param in self.key.parameters():
            param.requires_grad = False
        for param in self.value.parameters():
            param.requires_grad = False
        
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.decay_factor = 0.9

        #self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B,T,C = x.shape

        k = self.key(x)   # (B, T, C)
        q = self.query(x) # (B, T, C)
        v = self.value(x)
        
        # product v * k^T
        M_seq = torch.einsum("btf,btd->btfd", v, k) # (B, T, D_v, D_k)

        #  decay
        decay = self.decay_factor ** torch.arange(T, device=x.device, dtype=x.dtype)
        decay = decay[None, :, None, None]
        M_seq = M_seq * decay

        # cumulative sum across time
        M_cum = torch.cumsum(M_seq, dim=1) # (B, T, D_v, D_k)

        # query: (B, T, D_k)
        # multiply memory (D_v x D_k) by query (D_k) to give the output ouput (D_v)
        out = torch.einsum("btvk,btk->btv", M_cum, q) * (1/8.0)# (B, T, D_v)

        #print("output mean is"+str(M_cum.mean()))
        return out

class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel """

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.projs = nn.ModuleList([nn.Linear(head_size, n_embd) for _ in range(num_heads)])
        #self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        #self.proj = nn.Linear(n_embd, n_embd)
        #self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Each head projects separately
        head_outputs = []
        for h, proj in zip(self.heads, self.projs):
            head_out = h(x)              # (B, T, head_size)
            head_proj = proj(head_out)   # (B, T, n_embd)
            head_outputs.append(head_proj)

        # Add over heads
        out = sum(head_outputs)          # (B, T, n_embd)
        #out = self.dropout(out)
        #out = torch.cat([h(x) for h in self.heads], dim=-1)
        #out = sum(h(x) for h in self.heads)  # shape: (B, T, D)
        #print("Output after adding over the heads"+str(out.shape))
        #out = self.dropout(self.proj(out))
        return out
'''
class FeedFoward(nn.Module):
    """ a simple linear layer followed by a non-linearity """

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)
'''
class Block(nn.Module):
    """ Transformer block: communication followed by computation """

    def __init__(self, n_embd, n_head):
        # n_embd: embedding dimension, n_head: the number of heads we'd like
        super().__init__()
        head_size = n_embd #// n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        #self.ffwd = FeedFoward(n_embd)
        #self.ln1 = nn.LayerNorm(n_embd)
        #self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x =  self.sa(x)
        #x = x + self.ffwd(x)
        return x

# super simple bigram model
class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        #self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        #self.ln_f = nn.LayerNorm(n_embd) # final layer norm
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # idx and targets are both (B,T) tensor of integers
        tok_emb = self.token_embedding_table(idx) # (B,T,C)
        #pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T,C)
        x = tok_emb #+ 0 * pos_emb # (B,T,C)
        x = self.blocks(x) # (B,T,C)
        #x = self.ln_f(x) # (B,T,C)
        logits = self.lm_head(x) # (B,T,vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # crop idx to the last block_size tokens
            idx_cond = idx[:, -block_size:]
            # get the predictions
            logits, loss = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

model = BigramLanguageModel()
#model.load_state_dict(torch.load("bigram_model.pt"))
model = model.to(device)
# print the number of parameters in the model
print(sum(p.numel() for p in model.parameters())/1e6, 'M parameters')

# save the initial model
torch.save(model.state_dict(), "bigram_model_init.pt")

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        with open("loss_log.txt", "a") as f:
            f.write(f"{iter} {losses['train']:.6f} {losses['val']:.6f}\n")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

#model = BigramLanguageModel().to(device)
# ... train your model ...

# save the final model
torch.save(model.state_dict(), "bigram_model_1L.pt")


'''
model.load_state_dict(torch.load("bigram_model.pt"))
# generate from the model
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(model.generate(context, max_new_tokens=4000)[0].tolist()))
'''
'''
model = BigramLanguageModel().to(device)
model.load_state_dict(torch.load("bigram_model_1L.pt"))
#model.eval()  

context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(model.generate(context, max_new_tokens=2000)[0].tolist()))
'''
