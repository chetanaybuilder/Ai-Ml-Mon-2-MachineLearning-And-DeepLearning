import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader


# Device selection
device = "cuda" if torch.cuda.is_available() else "cpu"


# Creating training data
x = torch.linspace(0, 10, 100).reshape(-1, 1)
y = 2 * x + 1


# Dataset and dataloader
dataset = TensorDataset(x, y)
loader = DataLoader(dataset, batch_size=16, shuffle=True)


# Creating a model
model = nn.Linear(1, 1).to(device)


# Loss
criterion = nn.MSELoss()


# Optimizer
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)


# Creating the training loop
for epoch in range(100):
    model.train()

    # Nested loop responsible for retrieval
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        predictions = model(xb)
        loss = criterion(predictions, yb)

        loss.backward()
        optimizer.step()

    # Evaluation
    model.eval()
    with torch.no_grad():
        print(model(torch.tensor([[5.0]], device=device)).item())
