from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torchvision import transforms


class Letterbox:
    def __init__(self, size=(384, 384), fill=(124, 116, 104)):
        self.size = size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        target_width, target_height = self.size
        width, height = img.size
        scale = min(target_width / width, target_height / height)
        new_size = (round(width * scale), round(height * scale))
        img = img.resize(new_size, Image.Resampling.BILINEAR)

        canvas = Image.new("RGB", self.size, self.fill)
        x = (target_width - new_size[0]) // 2
        y = (target_height - new_size[1]) // 2
        canvas.paste(img, (x, y))
        return canvas


def create_mobilenet_v3_small(num_classes=2, dropout=0.2):
    model = torchvision.models.mobilenet_v3_small(weights=None)
    model.classifier[2] = nn.Dropout(p=dropout)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


class ImageClassifier:
    def __init__(self, checkpoint_path: str | Path | None = None, device: str | None = None):
        project_root = Path(__file__).resolve().parents[1]
        if checkpoint_path is None:
            checkpoint_path = project_root / "checkpoints" / "mobilenet_v3_small_seed_42.pth"
        self.checkpoint_path = Path(checkpoint_path)

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)

        self.class_names = list(checkpoint["class_names"])
        self.img_size = int(checkpoint["img_size"])
        mean = tuple(checkpoint["mean"])
        std = tuple(checkpoint["std"])
        dropout = float(checkpoint.get("config", {}).get("dropout", 0.2))

        model = create_mobilenet_v3_small(num_classes=len(self.class_names), dropout=dropout)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        model.eval()
        self.model = model

        self.transform = transforms.Compose([
            transforms.Lambda(lambda img: img.convert("RGB")),
            Letterbox(size=(self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    @torch.inference_mode()
    def predict_image(self, image: Image.Image) -> dict:
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(tensor), dim=1)[0].cpu().tolist()

        prob_human = float(probs[0])
        prob_ai = float(probs[1])
        predicted_index = int(prob_ai >= 0.5)

        return {
            "predicted_label": self.class_names[predicted_index],
            "predicted_index": predicted_index,
            "probability_ai": prob_ai,
            "probability_human": prob_human,
        }
