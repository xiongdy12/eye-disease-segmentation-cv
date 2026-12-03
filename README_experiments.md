# Experiments

- `experiments/Eye_Disease_Final_CV.ipynb`: ORB/RANSAC same-eye grouping,
  eye-level grouped 5-fold CV, DeepLabV3+ (ResNet-18) training, leakage comparison, RFMiD
  external test.
- `Service/app.py`: Flask inference service (`/health`, `/predict`); `measure_latency.py` times it.
- `figures/make_figs.py`: architecture and workflow figures.

Set credentials as environment variables (see `.env.example`); never commit a real key.
