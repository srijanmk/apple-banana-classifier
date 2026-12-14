import sys
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

IMAGE_SIZE = 64
MODEL_PATH = "apple_banana.pth"
CLASS_NAMES = ["apple", "banana"]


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
model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
model.eval()

transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
])

image_path = sys.argv[1]
image = Image.open(image_path).convert("RGB")
tensor = transform(image).unsqueeze(0)

with torch.no_grad():
    probabilities = torch.softmax(model(tensor), dim=1)[0]

best = probabilities.argmax().item()
print(f"{CLASS_NAMES[best]} ({probabilities[best] * 100:.1f}% confident)")