# Data

- `masks/{train,valid,test}/*_mask.png`: semantic segmentation masks (pixel value = class index,
  see `_classes.csv` in each folder). Original images are not redistributed; obtain them from the
  Roboflow project `eye-disease-p28q2/eye-disease-final-aurst`, version 3 (png-mask-semantic export).
- `eye_groups.csv`: one row per image.
  `file` image file name · `rf_split` original Roboflow split · `src` source image ID ·
  `label` diagnosis class index · `group` eye-group ID from ORB/RANSAC same-eye detection ·
  `is_rep` group representative used in val/test · `fold` eye-level cross-validation fold.

Masks and eye groups are released under CC BY 4.0.
