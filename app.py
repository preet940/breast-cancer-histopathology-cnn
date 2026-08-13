import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

# ---- Model architecture (must match training exactly) ----
class CNNv2(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(32 * 24 * 24, 128)
        self.fc2 = nn.Linear(128, 2)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# ---- Load the trained model ----
@st.cache_resource
def load_model():
    model = CNNv2()
    model.load_state_dict(torch.load('cnn_model.pth', map_location='cpu'))
    model.eval()
    return model

model = load_model()

transform = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor()
])

# ---- UI ----
st.set_page_config(page_title="Breast Cancer Tissue Classifier", page_icon="🔬")
st.title("🔬 Breast Cancer Histopathology Classifier")
st.write(
    "Upload a histopathology image patch (96x96 tissue scan) to predict whether it contains "
    "metastatic tumor tissue. Model: CNN trained on a subset of the PatchCamelyon dataset."
)

st.warning(
    "⚠️ This is a learning/portfolio project trained on a small subset of data (5,000 images) — "
    "**not** a clinical-grade tool. It should never be used for actual medical diagnosis."
)

st.divider()

uploaded_file = st.file_uploader("Upload a tissue image patch", type=["png", "jpg", "jpeg", "tif"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption="Uploaded image", width=200)

    input_tensor = transform(image).unsqueeze(0)  # add batch dimension

    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)[0]
        predicted_class = torch.argmax(probabilities).item()
        confidence = probabilities[predicted_class].item()

    st.divider()

    if predicted_class == 1:
        st.error(f"⚠️ Tumor tissue predicted — confidence: {confidence:.1%}")
    else:
        st.success(f"✅ No tumor tissue predicted — confidence: {confidence:.1%}")

    st.caption(
        f"No Tumor probability: {probabilities[0]:.1%} | Tumor probability: {probabilities[1]:.1%}"
    )