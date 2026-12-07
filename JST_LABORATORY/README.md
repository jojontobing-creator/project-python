# JST Laboratory — Advanced Multi-Method Neural Network Lab

Platform laboratorium web interaktif untuk analisis, perhitungan langkah demi langkah, visualisasi arsitektur neuron, dan eksperimen berbagai metode **Jaringan Saraf Tiruan (JST)**.

Seluruh rumus, tahapan pelatihan, dan contoh hitung manual 5 metode inti diselaraskan dengan **Panduan_Lengkap_Perhitungan_Metode_JST.docx**:
1. **Perceptron** (`net = Σxᵢwᵢ + b`, fungsi step, aturan update Perceptron)
2. **Adaline** (keluaran linear, `E = ½(t - y)²`, aturan Delta / Widrow-Hoff)
3. **MLP dengan Backpropagation** (forward propagation, chain-rule `δₒ` & `δₕ`, SGD / Momentum / Adam)
4. **RBFN** (jarak ke center, aktivasi Gaussian `φⱼ(x)`, matriks desain `Φ`, estimasi Least Squares / Ridge)
5. **LVQ** (jarak Euclidean ke prototype, pemenang `w*`, geser mendekati/menjauhi sampel)

Serta total **19 metode JST** dalam katalog (varian konvensional, Hebb Rule, Kohonen SOM, Hopfield Network, Deep MLP, Autoencoder, dan ELM).

## Cara Menjalankan

```bash
cd "D:\Jaringan saraf Tiruan\JST_LABORATORY"
python run.py
```

Buka browser ke `http://127.0.0.1:8000`.

## Menjalankan Pengujian

```bash
cd "D:\Jaringan saraf Tiruan\JST_LABORATORY"
pytest backend/tests
```
