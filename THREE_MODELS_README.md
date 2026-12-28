# Three-model comparison

`three_model_comparison.ipynb` runs the three models from the methodology side by side on the same yams, the same 5 testing rounds (split by yam) and seeds 1 to 5. `compare_models.py` must sit in the same folder as the notebook.

| Model | Images | Network | Rotten photos in training |
| --- | --- | --- | --- |
| Model 1 | Original photos | From-scratch network from the 28 December notebook, without its augmentation layers | All |
| Model 2 | Original photos | MobileNetV2, ImageNet weights, base frozen | All |
| Model 3 | Background removed with Segment Anything | MobileNetV2, ImageNet weights, base frozen | All |
| Model 3a (optional) | Cropped to the yam, background kept | MobileNetV2, ImageNet weights, base frozen | All |
| Model 3b | Background removed with Segment Anything | MobileNetV2, ImageNet weights, base frozen | Only photos where the rot is visible or unsure |

All models: 15 epochs, batch size 8, Adam 0.001, class weights per round, no augmentation.

## Before you run it

1. Install Segment Anything and PyTorch:
   `pip install torch torchvision` and
   `pip install git+https://github.com/facebookresearch/segment-anything.git`
2. Download the SAM checkpoint (about 375 MB) into `D:\yam_dataset`:
   https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
3. Check that the photos are in `D:\yam_dataset\yamjpg\<class>\<yam id>\`, with no loose photos in the class folders.

## Running order

1. Step 0c creates `metadata.csv`, one row per photo. Fill in market, background, angle and, for rotten photos, rot_visible (yes, no or unsure), with the trader where possible. `photos/draft_labels_19_photos.csv` has draft values for the first 19 photos to check and copy in. Model 3b runs only when every rotten photo has a rot_visible value.
2. Step 1 segments every photo (about 10 to 20 seconds per photo on a CPU). It tries one click in the centre first and adds a box only when the first mask fails its checks. It keeps the largest piece of each mask and fills holes. Scores and checks go to `sam_log.csv`.
3. Step 2 saves `mask_check_healthy_yam.jpg` and `mask_check_rotten_yam.jpg`. Photos that failed a check start as "check" in `mask_qc.csv`. Look at every mask and set each photo's status to good, fixed or dropped. To fix a mask, add clicks in `clicks.csv` (label 0 = background), put the photo keys in `REDO`, and run Step 1 again.
4. Step 3 makes the masked and cropped photos.
5. Steps 4 to 6 train every model over 5 rounds and 5 seeds and save `results_<model>.csv` and `predictions_<model>.csv` (every test photo's prediction). If the run stops, run Step 6 again and it carries on.
6. Step 6b compares the models: eight scores with 95% confidence intervals from resampling yams, the confusion table, the difference between each pair of models with its own interval, and a chart (`comparison_scores_and_yams.png`).
7. Step 6c splits recall into rotten photos with and without visible rot.
8. Step 7 draws Grad-CAM heat maps for H01, H10, R02 and R05 and saves `gradcam_share.csv`, the share of each heat map that falls on the yam.

## Notes

- MobileNetV2's base is frozen, so the notebook works out its output for each photo once and trains only the small top layer. This gives the same model as the pilot code in much less time, but the numbers will not match the pilot's seed results to the digit.
- Dropped photos are left out of all models, so every model is tested on the same photos.
- `compare_models.py` was checked on the 6 December seed results and reproduces the pilot report's numbers.
- The notebook was tested end to end on dummy images. It has not yet been run on the real yam photos.
