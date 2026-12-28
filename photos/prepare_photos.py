"""
Make small copies of the yam photos for the GitHub repository.

Two ways to use it:

1. Photos already sorted on your laptop (yamjpg\\healthy_yam\\H01\\..., yamjpg\\rotten_yam\\R01\\...):
       python prepare_photos.py --source D:\\yam_dataset\\yamjpg

2. All 85 photos in one folder, plus a file photo_list.csv in that folder with the columns
   file, class, yam  (for example: IMG_0432.jpg, healthy_yam, H01):
       python prepare_photos.py --source D:\\all_85_photos

The small copies go into the folder yamjpg next to this script, sorted as
yamjpg\\<class>\\<yam id>\\<photo>. The longest side of each photo becomes 1000 pixels,
the EXIF rotation is applied, and the file names stay the same.
Then commit and push the yamjpg folder.
"""
import argparse, csv, os, sys
from PIL import Image, ImageOps

CLASSES = ["healthy_yam", "rotten_yam"]
EXTENSIONS = (".jpg", ".jpeg", ".png")

parser = argparse.ArgumentParser()
parser.add_argument("--source", required=True, help="folder with the original photos")
parser.add_argument("--size", type=int, default=1000, help="longest side in pixels")
args = parser.parse_args()

out_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yamjpg")

# work out which photo goes where
jobs = []        # (source path, class, yam id, file name)
list_file = os.path.join(args.source, "photo_list.csv")
if os.path.exists(list_file):
    with open(list_file, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            row = {k.strip().lower(): v.strip() for k, v in row.items()}
            if row["class"] not in CLASSES:
                sys.exit("Unknown class '%s' for %s. Use healthy_yam or rotten_yam." % (row["class"], row["file"]))
            path = os.path.join(args.source, row["file"])
            if not os.path.exists(path):
                sys.exit("Missing photo: " + path)
            jobs.append((path, row["class"], row["yam"], row["file"]))
else:
    for class_name in CLASSES:
        class_path = os.path.join(args.source, class_name)
        if not os.path.isdir(class_path):
            sys.exit("No folder " + class_path + ", and no photo_list.csv in " + args.source)
        for yam_id in sorted(os.listdir(class_path)):
            yam_path = os.path.join(class_path, yam_id)
            if not os.path.isdir(yam_path):
                print("Skipping loose file (not in a yam folder):", yam_path)
                continue
            for file_name in sorted(os.listdir(yam_path)):
                if file_name.lower().endswith(EXTENSIONS):
                    jobs.append((os.path.join(yam_path, file_name), class_name, yam_id, file_name))

# shrink and save
counts = {}
for path, class_name, yam_id, file_name in jobs:
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    scale = min(1.0, args.size / max(img.size))
    img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    out_dir = os.path.join(out_root, class_name, yam_id)
    os.makedirs(out_dir, exist_ok=True)
    out_name = os.path.splitext(file_name)[0] + ".jpg"
    img.save(os.path.join(out_dir, out_name), quality=90)
    counts[(class_name, yam_id)] = counts.get((class_name, yam_id), 0) + 1

# report
total_bytes = 0
for dirpath, _, files in os.walk(out_root):
    total_bytes += sum(os.path.getsize(os.path.join(dirpath, f)) for f in files)
for class_name in CLASSES:
    yams = sorted(y for c, y in counts if c == class_name)
    print(class_name, len(yams), "yams:", ", ".join("%s (%d)" % (y, counts[(class_name, y)]) for y in yams))
odd = [k for k, n in counts.items() if n != 5]
if odd:
    print("CHECK: these yams do not have 5 photos:", odd)
print(len(jobs), "photos saved in", out_root, "| total", round(total_bytes / 1e6, 1), "MB")
