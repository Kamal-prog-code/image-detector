import torch, numpy as np
from torchvision import transforms
from mtcnn_multiclass_training import PNet

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

def load_custom_detector(
        weights="pnet_best.pth",
        num_classes=len(CLASS_NAMES),
        device: str | None = None):

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    model = PNet(num_classes=num_classes)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.eval().to(device)

    preprocess = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((12, 12)),
        transforms.ToTensor(),
    ])

    @torch.no_grad()
    def detector(img_np: np.ndarray):
        """
        Accepts BGR or RGB NumPy image, returns a list[dict] matching DetectionOut.
        We treat the whole image as one 'box' predicted by P-Net.
        """
        if img_np.dtype != np.uint8:
            img_np = (img_np * 255).astype(np.uint8)

        if img_np.shape[2] == 3:
            img_rgb = img_np[:, :, ::-1]
        else:
            img_rgb = img_np

        input_tensor = preprocess(img_rgb).unsqueeze(0).to(device)
        logits, bbox_pred = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]
        score, cls_idx = probs.max(0)
        label = CLASS_NAMES[int(cls_idx)]

        dx1, dy1, dx2, dy2 = bbox_pred[0].cpu().numpy()
        H, W = img_np.shape[:2]
        x1 = float(dx1 / 12 * W)
        y1 = float(dy1 / 12 * H)
        x2 = float(dx2 / 12 * W)
        y2 = float(dy2 / 12 * H)

        return [{
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "score": float(score),
            "label": label
        }]

    return detector
