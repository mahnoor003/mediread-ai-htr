import os
import xml.etree.ElementTree as ET

XML_DIR = "dataset/iam_onDB/raw_strokes/xml"
IMG_DIR = "dataset/iam_onDB/raw_strokes/images"
LABEL_FILE = "dataset/iam_onDB/labels.txt"

labels = []

for xml_file in os.listdir(XML_DIR):
    if not xml_file.endswith(".xml"):
        continue
    tree = ET.parse(os.path.join(XML_DIR, xml_file))
    root = tree.getroot()

    word_id = root.attrib.get("id")
    text = root.find("text").text.strip()
    img_name = word_id + ".png"  # adjust if image names match this pattern

    if os.path.exists(os.path.join(IMG_DIR, img_name)):
        labels.append(f"{img_name} {text}")

with open(LABEL_FILE, "w") as f:
    f.write("\n".join(labels))

print(f"✅ Generated {len(labels)} labels in {LABEL_FILE}")
