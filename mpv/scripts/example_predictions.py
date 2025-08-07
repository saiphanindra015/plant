import torch
import matplotlib.pyplot as plt
import random
from scripts.dataloader import val_dataset, train_dataset
import timm
import torch.nn as nn

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load model
model = timm.create_model('vit_base_patch16_224', pretrained=False)
model.head = nn.Linear(model.head.in_features, 2)
model.load_state_dict(torch.load("vit_plant_classifier.pth"))
model.to(device)
model.eval()

# Visualize random predictions
num_examples = 8
examples = random.sample(range(len(val_dataset)), num_examples)

plt.figure(figsize=(12, 6))
for idx, i in enumerate(examples):
    img, true_label = val_dataset[i]
    with torch.no_grad():
        output = model(img.unsqueeze(0).to(device))
        pred_label = torch.argmax(output, 1).item()
    
    # Denormalize for display
    img_disp = img.permute(1, 2, 0).numpy()
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    img_disp = std * img_disp + mean
    img_disp = img_disp.clip(0, 1)

    plt.subplot(2, 4, idx + 1)
    plt.imshow(img_disp)
    plt.title(f"True: {train_dataset.classes[true_label]}\nPred: {train_dataset.classes[pred_label]}")
    plt.axis('off')

plt.tight_layout()
plt.show()
