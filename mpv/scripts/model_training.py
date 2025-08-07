import torch
import torch.nn as nn
import torch.optim as optim
import timm
from scripts.dataloader import train_loader, val_loader  # Import data loaders

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load pretrained Vision Transformer and modify classifier head
model = timm.create_model('vit_base_patch16_224', pretrained=True)
model.head = nn.Linear(model.head.in_features, 2)  # Two classes: Tulsi and Neem
model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

num_epochs = 10

# Training loop
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
    avg_loss = running_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")

# Save the trained model
torch.save(model.state_dict(), "vit_plant_classifier.pth")
print("Model training completed and saved as vit_plant_classifier.pth")
