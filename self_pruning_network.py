import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

# ── 1. PrunableLinear Layer ──────────────────────────────────────────────────

class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight and bias
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        self.bias   = nn.Parameter(torch.zeros(out_features))

        # Gate scores — same shape as weight, also learnable
        self.gate_scores = nn.Parameter(torch.ones(out_features, in_features))

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)       # squeeze to [0, 1]
        pruned_weights = self.weight * gates           # element-wise mask
        return F.linear(x, pruned_weights, self.bias)  # y = xW^T + b

    def get_gates(self):
        return torch.sigmoid(self.gate_scores)


# ── 2. Network using PrunableLinear ──────────────────────────────────────────

class SelfPruningNet(nn.Module):
    def __init__(self):
        super().__init__()
        # CIFAR-10: 3×32×32 = 3072 inputs, 10 classes
        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)   # flatten
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def sparsity_loss(self):
        """L1 norm of all gate values across every PrunableLinear layer."""
        total = 0.0
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                total += module.get_gates().abs().sum()
        return total


# ── 3. Data Loading ───────────────────────────────────────────────────────────

def get_loaders(batch_size=128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    train_ds = datasets.CIFAR10(root='./data', train=True,  download=True, transform=transform)
    test_ds  = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    return (DataLoader(train_ds, batch_size=batch_size, shuffle=True),
            DataLoader(test_ds,  batch_size=batch_size, shuffle=False))


# ── 4. Training Function ──────────────────────────────────────────────────────

def train(lam, epochs=10):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model  = SelfPruningNet().to(device)
    opt    = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_loader, test_loader = get_loaders()

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            opt.zero_grad()
            logits = model(images)

            cls_loss = F.cross_entropy(logits, labels)
            sp_loss  = model.sparsity_loss()
            loss     = cls_loss + lam * sp_loss   # ← Total Loss formula

            loss.backward()
            opt.step()
            total_loss += loss.item()

        print(f"  λ={lam} | Epoch {epoch+1}/{epochs} | Loss={total_loss/len(train_loader):.4f}")

    # Evaluate
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            preds   = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
    accuracy = correct / total * 100

    # Sparsity: % of gates below threshold 0.01
    all_gates = []
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, PrunableLinear):
                all_gates.append(m.get_gates().cpu().flatten())
    all_gates   = torch.cat(all_gates).numpy()
    sparsity    = (all_gates < 0.01).mean() * 100

    return accuracy, sparsity, all_gates


# ── 5. Main: run for three λ values ──────────────────────────────────────────

if __name__ == '__main__':
    lambdas = [1e-5, 1e-3, 1e-1]   # low / medium / high
    results = {}

    for lam in lambdas:
        print(f"\n{'='*50}\nTraining with λ = {lam}\n{'='*50}")
        acc, sparsity, gates = train(lam, epochs=10)
        results[lam] = (acc, sparsity, gates)
        print(f"  → Test Accuracy: {acc:.2f}%  |  Sparsity: {sparsity:.2f}%")

    # ── 6. Print results table ────────────────────────────────────────────────
    print("\n\nResults Summary")
    print(f"{'Lambda':<12} {'Test Accuracy':>15} {'Sparsity (%)':>15}")
    print("-" * 45)
    for lam, (acc, sp, _) in results.items():
        print(f"{lam:<12} {acc:>14.2f}% {sp:>14.2f}%")

    # ── 7. Plot gate distribution for best accuracy model ─────────────────────
    best_lam = max(results, key=lambda l: results[l][0])
    best_gates = results[best_lam][2]

    plt.figure(figsize=(8, 4))
    plt.hist(best_gates, bins=50, color='steelblue', edgecolor='black')
    plt.title(f'Gate Value Distribution (λ={best_lam})')
    plt.xlabel('Gate Value')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig('gate_distribution.png', dpi=150)
    print("\nPlot saved as gate_distribution.png")