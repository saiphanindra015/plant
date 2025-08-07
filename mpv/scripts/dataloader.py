from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from scripts.preprocessing import transform_train, transform_val  # Import transforms from preprocessing script

# Load datasets
train_dataset = ImageFolder('dataset/train', transform=transform_train)
val_dataset = ImageFolder('dataset/val', transform=transform_val)

# Create data loaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
