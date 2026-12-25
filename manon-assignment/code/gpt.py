import torch
import torch.nn as nn
from torch.nn import functional as F

from pathlib import Path
import pandas as pd
import random
import time

from data_augmentation import augment_data

DATASET_PATH = Path(__file__).resolve().parent / "data"
Path(DATASET_PATH).mkdir(exist_ok=True)

MODEL_OUTPUT_PATH = Path(__file__).resolve().parent / "models"
Path(MODEL_OUTPUT_PATH).mkdir(parents=True, exist_ok=True)

device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
eval_iters = 200

# starter configuration
CONFIGS = {
    "starter": dict(
        batch_size=64, block_size=256, max_iters=5000,
        eval_interval=500, learning_rate=3e-4,
        n_embd=384, n_head=6, n_layer=6, dropout=0.2,
    )
}

# testing other model size
# tests how much capacity the model needs
CONFIGS["small"] = {
    **CONFIGS["starter"], "n_embd": 96, "n_layer": 2
}
CONFIGS["medium"] = {
    **CONFIGS["starter"], "n_embd": 192, "n_layer": 4
}
CONFIGS["large"] = {
    **CONFIGS["starter"], "n_embd": 288, "n_layer": 4
}
CONFIGS["extra_large"] = {
    **CONFIGS["starter"], "n_embd": 312, "n_layer": 6
}

# test different block / batch size
# tests how much context the model needs
CONFIGS["medium_block32"] = {
    **CONFIGS["medium"], "block_size": 32, "batch_size": 512
}
CONFIGS["medium_block64"] = {
    **CONFIGS["medium"], "block_size": 64, "batch_size": 256
}
CONFIGS["medium_block128"] = {
    **CONFIGS["medium"], "block_size": 128, "batch_size": 128
}
CONFIGS["medium_block512"] = {
    **CONFIGS["medium"], "block_size": 512, "batch_size": 32
}

# test different hyperparameters
CONFIGS["m_b512_lr_1e-3"] = {**CONFIGS["medium_block512"], "learning_rate": 1e-3}

CONFIGS["m_b512_drop_03"] = {**CONFIGS["m_b512_lr_1e-3"], "dropout": 0.3}
CONFIGS["m_b512_drop_01"] = {**CONFIGS["m_b512_lr_1e-3"], "dropout": 0.1}

CONFIGS["m_b512_heads_1"] = {**CONFIGS["m_b512_lr_1e-3"], "n_head": 1}
CONFIGS["m_b512_heads_12"] = {**CONFIGS["m_b512_lr_1e-3"], "n_head": 12}

# final
CONFIGS["long_m_b512_lr_1e-3"] = {**CONFIGS["m_b512_lr_1e-3"], "max_iters": 10000}
CONFIGS["long_m_b512_drop_01"] = {**CONFIGS["m_b512_drop_01"], "max_iters": 10000}

def set_config(config):
    global batch_size, block_size, max_iters, eval_interval, learning_rate
    global n_embd, n_head, n_layer, dropout

    batch_size = config["batch_size"]
    block_size = config["block_size"]
    max_iters = config["max_iters"]
    eval_interval = config["eval_interval"]
    learning_rate = config["learning_rate"]
    n_embd = config["n_embd"]
    n_head = config["n_head"]
    n_layer = config["n_layer"]
    dropout = config["dropout"]

set_config(CONFIGS["starter"])

# ------------
def load_data(filename):
    files = [DATASET_PATH / f"{name}.txt" for name in ("train", "val", "test")]

    if not all(file.exists() for file in files):
        songs = Path(filename).read_text(encoding="utf-8").splitlines(keepends=True)
        random.seed(0)
        random.shuffle(songs)

        train_end = int(0.8 * len(songs))
        val_end = int(0.9 * len(songs))
        splits = (songs[:train_end], songs[train_end:val_end], songs[val_end:])

        for file, split in zip(files, splits):
            file.write_text(augment_data(''.join(split)), encoding="utf-8")

    texts = [file.read_text(encoding="utf-8") for file in files]
    text = ''.join(texts)

    chars = sorted(set(text))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda ids: ''.join(chars[i] for i in ids)

    train_data, val_data, test_data = [torch.tensor(encode(t), dtype=torch.long) for t in texts]
    return train_data, val_data, test_data, vocab_size, encode, decode, text

# ------------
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
def estimate_loss(model):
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
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # input of size (batch, time-step, channels)
        # output of size (batch, time-step, head size)
        B,T,C = x.shape
        k = self.key(x)   # (B,T,hs)
        q = self.query(x) # (B,T,hs)
        # compute attention scores ("affinities")
        wei = q @ k.transpose(-2,-1) * k.shape[-1]**-0.5 # (B, T, hs) @ (B, hs, T) -> (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T)
        wei = F.softmax(wei, dim=-1) # (B, T, T)
        wei = self.dropout(wei)
        # perform the weighted aggregation of the values
        v = self.value(x) # (B,T,hs)
        out = wei @ v # (B, T, T) @ (B, T, hs) -> (B, T, hs)
        return out

class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel """

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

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

class Block(nn.Module):
    """ Transformer block: communication followed by computation """

    def __init__(self, n_embd, n_head):
        # n_embd: embedding dimension, n_head: the number of heads we'd like
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedFoward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd) # final layer norm
        self.lm_head = nn.Linear(n_embd, vocab_size)

        # better init, not covered in the original GPT video, but important, will cover in followup video
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # idx and targets are both (B,T) tensor of integers
        tok_emb = self.token_embedding_table(idx) # (B,T,C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T,C)
        x = tok_emb + pos_emb # (B,T,C)
        x = self.blocks(x) # (B,T,C)
        x = self.ln_f(x) # (B,T,C)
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

# dataset path
input_melodies_path = DATASET_PATH / 'inputMelodies.txt'

# split data
train_data, val_data, test_data, vocab_size, encode, decode, text = load_data(input_melodies_path)

@torch.no_grad()
def evaluate(model, split):
    data = {"train": train_data, "val": val_data, "test": test_data}[split]
    was_training = model.training
    model.eval()
    total = 0.0

    for start in range(0, len(data) - 1, block_size):
        chunk = data[start:start + block_size + 1].to(device)
        x = chunk[:-1].unsqueeze(0)
        y = chunk[1:].unsqueeze(0)
        _, loss = model(x, y)
        total += loss.item() * y.numel()

    model.train(was_training)
    return total / (len(data) - 1)

def train_model():
    folder = MODEL_OUTPUT_PATH / run_name
    folder.mkdir(parents=True, exist_ok=True)

    curve = []
    started = time.perf_counter()

    best_val = float("inf")
    best_step = 0

    torch.manual_seed(1337)

    model = GPTLanguageModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    print(f"Run: {run_name}")
    print("Parameters:", sum(p.numel() for p in model.parameters()))

    for step in range(max_iters):
        x, y = get_batch("train")
        _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if (step + 1) % eval_interval == 0 or step == max_iters - 1:
            losses = estimate_loss(model)
            losses["val"] = evaluate(model, "val")
            print(
                f"Step {step + 1}: "
                f"train {losses['train']:.4f}, "
                f"val {losses['val']:.4f}"
            )

            curve.append({
                "step": step + 1,
                "train_loss": float(losses["train"]),
                "val_loss": float(losses["val"]),
            })

            pd.DataFrame(curve).to_csv(folder / "curve.csv", index=False)
            val_loss = float(losses["val"])
            if val_loss < best_val:
                best_val = val_loss
                best_step = step + 1
                torch.save(model.state_dict(), folder / "weights.pth")

    seconds = time.perf_counter() - started
    model.load_state_dict(torch.load(folder / "weights.pth", map_location=device, weights_only=True))
    final = {f"{s}_loss": evaluate(model, s) for s in ("train", "val", "test")}

    row = {
        "run": run_name,
        **config,
        "parameters": sum(p.numel() for p in model.parameters()),
        "training_seconds": seconds,
        **final,
        "best_step": best_step
    }
    results_file = MODEL_OUTPUT_PATH / "results.csv"
    pd.DataFrame([row]).to_csv(
        results_file, mode="a", header=not results_file.exists(), index=False
    )

    model.eval()
    with torch.no_grad():
        prompt = torch.tensor([encode("\n")], dtype=torch.long, device=device)
        samples = [
            decode(model.generate(prompt, 200)[0].tolist())
            for _ in range(3)
        ]
    (folder / "samples.txt").write_text("\n\n".join(samples), encoding="utf-8")

    return final["val_loss"]


# RUNS = ["starter", "extra_small", "small", "medium", "large", "extra_large"]
# RUNS = ["medium_block32", "medium_block64", "medium_block128"]
# RUNS = ["medium_block512", "lr_1e-3", "lr_1e-4"]
# RUNS = ["m_b512_lr_1e-3"]
# RUNS = ["m_b512_drop_03", "m_b512_drop_01", "m_b512_heads_1", "m_b512_heads_12"]
RUNS = ["long_m_b512_lr_1e-3", "long_m_b512_drop_01"]

if __name__ == "__main__":
    results = {}

    for run_name in RUNS:
        config = CONFIGS[run_name]
        set_config(config)
        results[run_name] = train_model()

    print("\nFinal validation losses:")
    for name, loss in results.items():
        print(f"{name}: {loss:.4f}")