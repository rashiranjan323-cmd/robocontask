import torch
import torch.nn as nn

IMG_SIZE = 64
NUM_CLASSES = 15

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
        self.fc = nn.Sequential(
            nn.Linear(32 * 16 * 16, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

model = OracleCNN(NUM_CLASSES)
model.load_state_dict(torch.load("oracle_cnn.pth", map_location="cpu"))
model.eval()

dummy_input = torch.randn(1, 1, IMG_SIZE, IMG_SIZE)

torch.onnx.export(
    model,
    dummy_input,
    "oracle_cnn.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=11,
    dynamo=False   
)

print("ONNX export completed successfully")