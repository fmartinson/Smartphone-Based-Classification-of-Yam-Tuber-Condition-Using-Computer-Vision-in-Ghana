# Yam photos

This folder holds small copies of the 85 pilot photos (17 yams, 5 photos each), sorted as
`yamjpg/<class>/<yam id>/<photo>.jpg`, so the three-model comparison can be run from the repository.

## How to fill it

1. Pull this branch and open a terminal in this `photos` folder.
2. If your photos are already sorted into yam folders on your laptop, run:

   `python prepare_photos.py --source D:\yam_dataset\yamjpg`

   If all 85 photos are in one folder, first put a file `photo_list.csv` in that folder with one row per photo and the columns `file,class,yam` (for example `IMG_0432.jpg,healthy_yam,H01`), then run:

   `python prepare_photos.py --source <that folder>`

3. Check the last lines it prints: 10 healthy yams and 7 rotten yams, 5 photos each, about 20 to 35 MB in total.
4. Commit and push the new `yamjpg` folder.

The script shrinks each photo so its longest side is 1000 pixels and applies the phone's rotation. The models shrink every photo to 224 x 224, so nothing they use is lost. The full-size originals stay on your laptop and in the Drive folder.
