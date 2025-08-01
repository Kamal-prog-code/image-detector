import os, argparse
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

class PNet(nn.Module):
    def __init__(self, num_classes):
        super(PNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 10, 3), nn.PReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(10, 16, 3), nn.PReLU(),
            nn.Conv2d(16, 32, 3), nn.PReLU()
        )
        self.classifier = nn.Conv2d(32, num_classes, 1)
        self.bbox_reg = nn.Conv2d(32, 4, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        f = self.features(x)
        cls_map = self.classifier(f)
        cls = self.pool(torch.sigmoid(cls_map)).view(x.size(0), -1)
        bbox_map = self.bbox_reg(f)
        bbox = self.pool(bbox_map).view(x.size(0), -1)
        return cls, bbox

class RNet(nn.Module):
    def __init__(self, num_classes):
        super(RNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 28, 3), nn.PReLU(), nn.MaxPool2d(3, 2),
            nn.Conv2d(28, 48, 3), nn.PReLU(), nn.MaxPool2d(3, 2),
            nn.Conv2d(48, 64, 2), nn.PReLU()
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 3 * 3, 128), nn.PReLU()
        )
        self.classifier = nn.Linear(128, num_classes)
        self.bbox_reg = nn.Linear(128, 4)

    def forward(self, x):
        f = self.features(x)
        flat = f.view(f.size(0), -1)
        out = self.fc(flat)
        cls = self.classifier(out)
        bbox = self.bbox_reg(out)
        return cls, bbox

class ONet(nn.Module):
    def __init__(self, num_classes):
        super(ONet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3), nn.PReLU(), nn.MaxPool2d(3, 2),
            nn.Conv2d(32, 64, 3), nn.PReLU(), nn.MaxPool2d(3, 2),
            nn.Conv2d(64, 64, 2), nn.PReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 2), nn.PReLU()
        )
        self.fc = nn.Sequential(
            nn.Linear(128 * 3 * 3, 256), nn.PReLU()
        )
        self.classifier = nn.Linear(256, num_classes)
        self.bbox_reg = nn.Linear(256, 4)
        self.landmark_reg = nn.Linear(256, 10)

    def forward(self, x):
        f = self.features(x)
        flat = f.view(f.size(0), -1)
        out = self.fc(flat)
        cls = self.classifier(out)
        bbox = self.bbox_reg(out)
        landmark = self.landmark_reg(out)
        return cls, bbox, landmark

class MtcnnMultiDataset(Dataset):
    def __init__(self, ann_file, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.samples = []
        with open(ann_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                path = parts[0]
                x1, y1, x2, y2 = map(float, parts[1:5])
                cls = int(parts[5])
                lm = list(map(float, parts[6:])) if len(parts) > 6 else None
                self.samples.append((path, (x1, y1, x2, y2), cls, lm))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, bbox, cls, lm = self.samples[idx]
        img = Image.open(os.path.join(self.img_dir, path)).convert("RGB")
        if self.transform:
            img = self.transform(img)
        target = {
            'bbox': torch.tensor(bbox, dtype=torch.float32),
            'label': torch.tensor(cls, dtype=torch.long)
        }
        if lm is not None:
            target['landmark'] = torch.tensor(lm, dtype=torch.float32)
        return img, target

def train_stage(stage, net, dataset, device, epochs, batch_size):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    net.to(device)
    cls_loss_fn = nn.CrossEntropyLoss()
    bbox_loss_fn = nn.SmoothL1Loss()
    lm_loss_fn = nn.MSELoss() if stage == 'onet' else None
    optimizer = optim.Adam(net.parameters(), lr=0.001)

    for epoch in range(1, epochs + 1):
        net.train()
        total_loss = 0.0
        for imgs, target in loader:
            imgs = imgs.to(device)
            labels = target['label'].to(device)
            bboxes = target['bbox'].to(device)

            if stage == 'onet':
                cls_logits, bbox_out, lm_out = net(imgs)
            else:
                cls_logits, bbox_out = net(imgs)
                lm_out = None

            loss = cls_loss_fn(cls_logits, labels)
            loss += 0.5 * bbox_loss_fn(bbox_out, bboxes)
            if lm_out is not None:
                landmarks = target['landmark'].to(device)
                loss += 1.0 * lm_loss_fn(lm_out, landmarks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Stage {stage} Epoch {epoch}/{epochs} Loss: {total_loss/len(loader):.4f}")
    torch.save(net.state_dict(), f"{stage}_best.pth")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train multi-class MTCNN stages")
    parser.add_argument('--stage', choices=['pnet', 'rnet', 'onet'], required=True)
    parser.add_argument('--num_classes', type=int, required=True)
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--ann_file', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--device', type=str, default=('cuda' if torch.cuda.is_available() else 'cpu'))
    args = parser.parse_args()

    if args.stage == 'pnet':
        net = PNet(num_classes=args.num_classes)
        crop = 12
    elif args.stage == 'rnet':
        net = RNet(num_classes=args.num_classes)
        crop = 24
    else:
        net = ONet(num_classes=args.num_classes)
        crop = 48

    transform = transforms.Compose([
        transforms.Resize((crop, crop)),
        transforms.ToTensor(),
    ])
    dataset = MtcnnMultiDataset(
        args.ann_file,
        os.path.join(args.data_dir, 'images'),
        transform
    )
    train_stage(args.stage, net, dataset, args.device, args.epochs, args.batch_size)
