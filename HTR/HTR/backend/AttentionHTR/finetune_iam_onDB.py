import os
import sys
import torch
from types import SimpleNamespace
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
from tqdm import tqdm

# -------------------------
# Add AttentionHTR repo to path
repo_root = os.path.dirname(__file__)
sys.path.append(repo_root)

from model.model import Model
from model.utils import AttnLabelConverter

# -------------------------
# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# -------------------------
# Model options
CHARSET_96 = (
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
)

# -------------------------
# Safe converter (maps unknown chars to 0)
class SafeAttnLabelConverter(AttnLabelConverter):
    def encode(self, text, batch_max_length=25):
        encoded_text = []
        for char in text:
            if char in self.dict:
                encoded_text.append(self.dict[char])
            else:
                encoded_text.append(0)  # unknown char
        length = [len(encoded_text)]
        return [encoded_text], length

converter = SafeAttnLabelConverter(CHARSET_96)

opt = SimpleNamespace(
    imgH=32,
    imgW=100,
    input_channel=1,
    output_channel=512,
    hidden_size=256,
    num_fiducial=20,
    batch_max_length=50,
    character=CHARSET_96,
    Transformation='TPS',
    FeatureExtraction='ResNet',
    SequenceModeling='BiLSTM',
    Prediction='Attn',
    rgb=False,
    PAD=False,
    sensitive=False,
)
opt.num_class = len(converter.character)

# -------------------------
# Dataset
class IAMStrokesDataset(Dataset):
    def __init__(self, strokes_dir, labels_file, imgH=32, imgW=100):
        self.strokes_dir = strokes_dir
        self.imgH = imgH
        self.imgW = imgW
        self.samples = []
        with open(labels_file, "r", encoding="utf-8") as f:
            for line in f:
                img_name, text = line.strip().split("|")
                self.samples.append((img_name, text))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_name, text = self.samples[idx]
        xml_path = os.path.join(self.strokes_dir, img_name.replace(".png", ".xml"))
        strokes = []
        if os.path.exists(xml_path):
            import xml.etree.ElementTree as ET
            tree = ET.parse(xml_path)
            root = tree.getroot()
            for line_elem in root.findall(".//handwritten-part/line"):
                for stroke_elem in line_elem.findall(".//stroke"):
                    stroke = []
                    for pt in stroke_elem.findall(".//point"):
                        x = float(pt.attrib.get("x", 0))
                        y = float(pt.attrib.get("y", 0))
                        stroke.append([x, y])
                    if stroke:
                        strokes.append(stroke)
        img = self.strokes_to_image(strokes)
        label, _ = converter.encode(text, opt.batch_max_length)
        label = torch.tensor(label[0], dtype=torch.long)  # flatten list
        return img, label

    def strokes_to_image(self, strokes):
        img = np.zeros((self.imgH, self.imgW), dtype=np.uint8)
        if len(strokes) > 0:
            all_points = np.array([pt for stroke in strokes for pt in stroke])
            min_xy = all_points.min(axis=0)
            max_xy = all_points.max(axis=0)
            range_xy = max_xy - min_xy
            range_xy[range_xy == 0] = 1
            scaled_strokes = []
            for stroke in strokes:
                scaled = [((pt[0]-min_xy[0])/range_xy[0]*(self.imgW-1),
                           (pt[1]-min_xy[1])/range_xy[1]*(self.imgH-1)) for pt in stroke]
                scaled_strokes.append(scaled)
            for stroke in scaled_strokes:
                for i in range(1, len(stroke)):
                    pt1 = (int(stroke[i-1][0]), int(stroke[i-1][1]))
                    pt2 = (int(stroke[i][0]), int(stroke[i][1]))
                    cv2.line(img, pt1, pt2, 255, 1)
        img = img.astype(np.float32)/255.0
        tensor = torch.tensor(img).unsqueeze(0)  # [1,H,W]
        return tensor

# -------------------------
# Collate function (pad labels to max length in batch)
def collate_fn(batch):
    imgs, labels = zip(*batch)
    imgs = torch.stack(imgs, 0)
    # pad labels to model's batch_max_length, not the longest in batch
    padded_labels = torch.zeros(len(labels), opt.batch_max_length, dtype=torch.long)
    for i, label in enumerate(labels):
        length = min(label.shape[0], opt.batch_max_length)
        padded_labels[i, :length] = label[:length]
    return imgs, padded_labels


# -------------------------
# DataLoader
dataset = IAMStrokesDataset(
    strokes_dir=os.path.join(os.path.dirname(__file__), "../dataset/iam_onDB/raw_strokes/images"),
    labels_file=os.path.join(os.path.dirname(__file__), "../dataset/iam_onDB/raw_strokes/labels.txt"),
    imgH=opt.imgH,
    imgW=opt.imgW
)
loader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)

# -------------------------
# Model
model = Model(opt).to(device)
model = torch.nn.DataParallel(model)

pretrained_path = os.path.join(repo_root, "models", "AttentionHTR-General-sensitive.pth")
state = torch.load(pretrained_path, map_location=device)
model.load_state_dict(state, strict=False)
model.train()
print("✅ Model ready for fine-tuning")

# -------------------------
# Loss and optimizer
criterion = torch.nn.CrossEntropyLoss(ignore_index=0)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# -------------------------
# Training loop
epochs = 10
for epoch in range(epochs):
    print(f"Epoch {epoch+1}/{epochs}")
    for imgs, labels in tqdm(loader):
        imgs = imgs.to(device)           # [B,1,H,W]
        labels = labels.to(device)       # [B, batch_max_length]
        
        text_input = labels[:, :-1]      # input to decoder
        text_target = labels[:, 1:]      # target for loss
        
        optimizer.zero_grad()
        preds = model(imgs, text_input, is_train=True)  # [B, T, C]
        preds = preds.permute(0,2,1)  # [B, C, T]
        preds = preds[:, :, :text_target.shape[1]]     # ensure same length
        
        loss = criterion(preds, text_target)
        loss.backward()
        optimizer.step()
    # Save checkpoint
    save_dir = os.path.join(repo_root, "models", "finetuned")
    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, f"AttentionHTR_iam_onDB_epoch{epoch+1}.pth"))
    print(f"✅ Checkpoint saved for epoch {epoch+1}")
