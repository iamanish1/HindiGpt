import torch 
import torch.nn as nn
import torch.nn.functional as F

text = "कलम चल।"

# 1. Build vocabulary mappings
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

# 2. Encode text into a 1D tensor of dtype=torch.long
data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)

# 3. Create shifted input X and target Y
X = data[:-1]
Y = data[1:]

# 4. Create the Bigram embedding table (vocab_size -> vocab_size) and compute logits
bigram_table = nn.Embedding(vocab_size, vocab_size)  # YOUR CODE HERE
logits = bigram_table(X)  # YOUR CODE HERE

# 5. Compute cross-entropy loss
loss = F.cross_entropy(logits, Y)  # YOUR CODE HERE

# 6. Create the AdamW optimizer
optimizer = torch.optim.AdamW(bigram_table.parameters(), lr=0.1)

# 7. Training loop (200 steps)
for step in range(200):
    # Forward pass: compute logits and loss (same two lines you already wrote above)
    logits = bigram_table(X)  # YOUR CODE HERE
    loss = F.cross_entropy(logits, Y)  # YOUR CODE HERE

    # Backward pass: clear gradients -> compute gradients -> update weights
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if step % 50 == 0 or step == 199:
        print(f"Step {step:3d} | Loss: {loss.item():.4f}")

print("Vocab size:", vocab_size)
print("Logits shape:", logits.shape)
print("Initial loss:", loss.item())