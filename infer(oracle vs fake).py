import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os

# ---------------- CONFIG ----------------
IMG_SIZE = 64
BATCH_SIZE = 1
SIM_THRESHOLD = 0.98
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ----------------------------------------

# ---------------- DATA ------------------
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor()
])

train_dataset = datasets.ImageFolder("dataset/train", transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False)

test_dataset = datasets.ImageFolder("dataset/test", transform=transform)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

fake_dataset = datasets.ImageFolder("dataset/fake", transform=transform)
fake_loader = DataLoader(fake_dataset, batch_size=BATCH_SIZE, shuffle=False)

NUM_CLASSES = len(train_dataset.classes)

# ---------------- MODEL -----------------
class OracleCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # EXACT SAME AS TRAINING
        self.fc = nn.Sequential(
            nn.Linear(32 * 16 * 16, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x, return_feat=False):
        x = self.conv(x)
        x = x.view(x.size(0), -1)

        # Feature = output of first FC layer
        feat = self.fc[0](x)

        if return_feat:
            return F.normalize(feat, dim=1)

        return self.fc(x)

model = OracleCNN(NUM_CLASSES).to(DEVICE)
model.load_state_dict(torch.load("oracle_cnn.pth", map_location=DEVICE))
model.eval()

# ---------------- BUILD ORACLE CENTROIDS -----------------
print("\nBuilding oracle centroids...")
features = [[] for _ in range(NUM_CLASSES)]

with torch.no_grad():
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        feat = model(imgs, return_feat=True)
        features[labels.item()].append(feat.squeeze(0))

centroids = torch.stack([
    torch.stack(f).mean(0) for f in features
]).to(DEVICE)

# ---------------- INFERENCE FUNCTION -----------------
def run_inference(loader, name):
    print(f"\n--- {name} ---")
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(DEVICE)
            feat = model(imgs, return_feat=True)

            sim = torch.mm(feat, centroids.T)
            best_sim, idx = sim.max(dim=1)

            if best_sim.item() >= SIM_THRESHOLD:
                print(f"Oracle | symbol={train_dataset.classes[idx.item()]} | sim={best_sim.item():.2f}")
            else:
                print(f"Fake   | sim={best_sim.item():.2f}")

# ---------------- RUN -----------------
run_inference(test_loader, "Oracle Test Images")
run_inference(fake_loader, "Fake Images")