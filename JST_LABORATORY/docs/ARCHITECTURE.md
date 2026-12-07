# Arsitektur JST Laboratory

- `backend/app/calculation_engine/`: Engine presisi numerik, registri rumus, fungsi aktivasi & turunan, kalkulasi gradien, dan pembangun trace per neuron/epoch.
- `backend/app/preprocessing/`: Pembersihan data, encoding target (label, bipolar, one-hot), pembagian stratified train/val/test, dan standardisasi fit-on-train-only.
- `backend/app/algorithms/`: Implementasi modular 5 metode konvensional inti, metode unsupervised, deep learning, dan hybrid.
- `backend/app/visualization/` & `frontend/`: Grafik loss/akurasi, distribusi error/aktivasi, confusion matrix, perubahan bobot `ΔW`, serta SVG interaktif untuk inspeksi perhitungan tiap neuron.
