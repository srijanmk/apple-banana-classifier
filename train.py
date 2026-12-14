import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ---------- Settings ----------
DATA_ROOT = "data"
IMAGE_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.001
MODEL_PATH = "apple_banana.pth"

# ---------- 1. Load the photos ----------
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])

train_data = datasets.ImageFolder(os.path.join(DATA_ROOT, "train"), transform=transform)
test_data = datasets.ImageFolder(os.path.join(DATA_ROOT, "test"), transform=transform)

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

print("Classes:", train_data.class_to_idx)
print("Training photos:", len(train_data), "| Test photos:", len(test_data))


# ---------- 2. Define the model ----------
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


model = SimpleCNN()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)


# ---------- 3. Test function ----------
def evaluate(loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    return correct / total


# ---------- 4. Train ----------
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)
    test_accuracy = evaluate(test_loader)
    print(f"Epoch {epoch + 1}/{EPOCHS} | loss: {avg_loss:.4f} | test accuracy: {test_accuracy * 100:.1f}%")

# ---------- 5. Accuracy per class ----------
model.eval()
class_names = train_data.classes
correct = [0, 0]
total = [0, 0]
with torch.no_grad():
    for images, labels in test_loader:
        predictions = model(images).argmax(dim=1)
        for label, prediction in zip(labels, predictions):
            total[label] += 1
            if label == prediction:
                correct[label] += 1
for i, name in enumerate(class_names):
    print(f"{name}: {correct[i]}/{total[i]} correct")

# ---------- 6. Save the trained model ----------
torch.save(model.state_dict(), MODEL_PATH)
print("Saved model to", MODEL_PATH)