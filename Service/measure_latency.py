"""Ukur latensi end-to-end inference service (dekode file -> prediksi -> diagnosis -> overlay -> PNG base64).

Jalankan di server deployment, di folder yang sama dengan app.py:
    python measure_latency.py <folder_citra> [jumlah_citra]
"""
import io, os, sys, time, statistics, platform
import numpy as np
from PIL import Image
import torch
import app as svc          # memuat model sekali, sama seperti saat Flask berjalan

folder = sys.argv[1]
n_max = int(sys.argv[2]) if len(sys.argv) > 2 else 100
files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))[:n_max]
assert files, f"Tidak ada citra di {folder}"
raw = [open(os.path.join(folder, f), "rb").read() for f in files]

def one(b):
    img = np.array(Image.open(io.BytesIO(b)).convert("RGB"))
    return svc.run_pipeline(img)

for b in raw[:5]:            # warm-up
    one(b)
times = []
for b in raw:
    t0 = time.perf_counter(); one(b); times.append(time.perf_counter() - t0)

cpu = platform.processor() or platform.machine()
print(f"Device: {svc.DEVICE} | CPU: {cpu} | torch threads: {torch.get_num_threads()} | n = {len(times)} citra")
print(f"Latensi end-to-end: mean {statistics.mean(times):.3f} s, median {statistics.median(times):.3f} s, "
      f"SD {statistics.stdev(times):.3f} s")
