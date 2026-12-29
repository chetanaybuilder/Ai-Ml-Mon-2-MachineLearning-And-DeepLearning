#imports and device selection
import torch
import torch.nn as nn

device = "cuda" if torch.cuda.is_available() else "cpu"


#synthetic data
x = torch.linspace(-2, 2, 256, device=device).view(-1, 1)
y = 2 * x + 1 + 0.1 * torch.randn_like(x)


#building the model
model = nn.Sequential(
    nn.Linear(1, 16),
    nn.ReLU(),
    nn.Linear(16, 1)
).to(device)


#loss function and optimizers
criterion = nn.MSELoss()
optimizer = torch.optim.AdamW(model.parameters(),lr=1e-4)


#learning rate test settings
lr , end_lr , steps = 1e-4 , 1.0 , 100
multiplier = (end_lr / lr) ** (1 / (steps - 1))
results = []


#the training loop
for step in range(steps):
    optimizer.param_groups[0]["lr"] = lr

    optimizer.zero_grad()
    loss = criterion(model(x),y)

    if not torch.isfinite(loss).item() or loss.item() > 100:
        break

    loss.backward()
    optimizer.step()

    results.append((lr,loss.item()))
    lr *= multiplier
