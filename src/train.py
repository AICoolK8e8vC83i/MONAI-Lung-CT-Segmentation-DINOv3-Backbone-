# Step 1: Load DINOv3 (ViT) model from Torch hub
from torchvision.models.feature_extraction import create_feature_extractor
import torch, torchvision as tv
import yaml 
from dataset import retrive_images

with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# === Load DINOv3 model ===
dino_v3 = torch.hub.load('facebookresearch/dinov3', 'dinov3_vits16')
dino_v3.eval() 

# === Create feature extractor ===
feature_extractor = create_feature_extractor(dino_v3, return_nodes={'blocks.11': 'feat', 'x_norm_patchtokens': 'cls'})

# === Load and preprocess images ===
preprocess = tv.transforms.Compose([
    tv.transforms.Resize((224, 224)),
    tv.transforms.ToTensor(),
    tv.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    # Find other torch vision transforms [here](https://pytorch.org/vision/stable/transforms.html)
])

# === Retrieve image paths from the specified directory ===
image_paths = retrive_images(config['data_dir'])

# === Process images and extract features ===
for img_path in image_paths:
    img = tv.io.read_image(img_path)
    img = preprocess(img).unsqueeze(0)  # Add batch dimension

    with torch.no_grad():
        features = feature_extractor(img)

    feat_map = features['feat']  # Feature map from the last transformer block
    cls_token = features['cls']   # Class token representation

    print(f"Image: {img_path}")
    print(f"Feature Map Shape: {feat_map.shape}")
    print(f"Class Token Shape: {cls_token.shape}")
    print("-" * 50)