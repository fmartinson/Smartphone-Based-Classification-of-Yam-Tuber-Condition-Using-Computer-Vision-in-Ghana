# Three-model comparison

`three_model_comparison.ipynb` runs the three models from the methodology side by side on the same yams, the same 5 testing rounds (split by yam) and seeds 1 to 5.

| Model | Images | Network |
| --- | --- | --- |
| Model 1 | Original photos | From-scratch network from the 28 December notebook, without its augmentation layers |
| Model 2 | Original photos | MobileNetV2, ImageNet weights, base frozen |
| Model 3 | Background removed with Segment Anything | MobileNetV2, ImageNet weights, base frozen |
| Model 3a (optional) | Cropped to the yam, background kept | MobileNetV2, ImageNet weights, base frozen |

All models: 15 epochs, batch size 8, Adam 0.001, class weights per round, no augmentation.

## Before you run it

1. Install Segment Anything and PyTorch:
   `pip install torch torchvision` and
   `pip install git+https://github.com/facebookresearch/segment-anything.git`
2. Download the SAM checkpoint (about 375 MB) into `D:\yam_dataset`:
   https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
3. Check that the photos are in `D:\yam_dataset\yamjpg\<class>\<yam id>\`, with no loose photos in the class folders.

## Running order

1. Step 1 segments every photo (a few seconds per photo on a CPU). Masks are saved in `masks\`.
2. Step 2 saves `mask_check_healthy_yam.jpg` and `mask_check_rotten_yam.jpg`. Look at every mask and set each photo's status in `mask_qc.csv` to good, fixed or dropped. To fix a mask, add clicks in `clicks.csv`, put the photo keys in `REDO`, and run Step 1 again.
3. Step 3 makes the masked and cropped photos.
4. Steps 4 to 6 train every model over 5 rounds and 5 seeds and save `results_model1.csv` to `results_model3a.csv`. If the run stops, run Step 6 again and it carries on.
5. Step 6b prints the comparison.
6. Step 7 draws Grad-CAM heat maps for H01, H10, R02 and R05 and saves `gradcam_share.csv`, the share of each heat map that falls on the yam.

## Notes

- MobileNetV2's base is frozen, so the notebook works out its output for each photo once and trains only the small top layer. This gives the same model as the pilot code in much less time, but the numbers will not match the pilot's seed results to the digit.
- Dropped photos are left out of all models, so every model is tested on the same photos.
- The notebook was tested end to end on dummy images. It has not yet been run on the real yam photos.
