# Import PyTorch and neural network utilities
import torch, torch.nn as nn, torch.nn.functional as F

# Ensure reproducible results
torch.manual_seed(0)

# Generate small training and validation datasets
xt, yt, xv, yv = torch.randn(20, 8), torch.randn(20, 1), torch.randn(20, 8), torch.randn(20, 1)

# Build a neural network with dropout regularization
net = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))

# Configure AdamW with weight decay
opt = torch.optim.AdamW(net.parameters(), lr=0.02, weight_decay=0.05)

# Initialize early stopping trackers
best, wait = float("inf"), 0

# Train for a maximum of 200 epochs
for ep in range(200):
    # Enable training mode
    net.train()

    # Apply noise augmentation and calculate training loss
    loss = F.mse_loss(net(xt + 0.2 * torch.randn_like(xt)), yt)

    # Update model parameters through backpropagation
    opt.zero_grad(); loss.backward(); opt.step()

    # Switch to evaluation mode
    net.eval()

    # Calculate validation loss without gradients
    with torch.no_grad(): val = F.mse_loss(net(xv), yv).item()

    # Track the best validation loss and patience
    best, wait = (val, 0) if val < best else (best, wait + 1)

    # Stop when validation stops improving
    if wait == 15 or ep == 199:
        print(f"ep={ep} | train={loss.item():.3f} | val={val:.3f} | best={best:.3f}")
        break