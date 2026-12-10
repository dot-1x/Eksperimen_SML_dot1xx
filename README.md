# Eksperimen SML dot1xx — Prediksi Harga Rumah

Eksperimen ini menyiapkan data untuk model regresi harga transaksi rumah. Targetnya adalah kolom `price`.

`house_price_raw.csv` berisi salinan asli `modified_data.csv` dari versi 1 dataset *House Price Prediction* oleh `debayank2024`. CSV berisi 4.600 baris dan 18 kolom. Kaggle mencantumkan lisensi MIT. [Sumber dataset](https://www.kaggle.com/datasets/debayank2024/house-price-prediction/data)

## Notebook eksperimen

Notebook mengikuti lima bagian template Dicoding dan memperlihatkan hasil pemuatan data, EDA, serta preprocessing yang dikerjakan langsung di setiap sel. [Template Eksperimen MSML](https://colab.research.google.com/drive/1vSTQWWgGqPGBGHvv8lbeGdoa5N92D_UC)

Gunakan Python 3.12 dan jalankan perintah berikut dari root repositori.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m nbconvert --execute --to notebook --output-dir /tmp preprocessing/Eksperimen_dot1xx.ipynb
```

Secara default notebook menulis dataset terolah ke `preprocessing/house_price_preprocessing/`. Tetapkan `SML_PREPROCESS_OUTPUT` untuk mengarahkan ekspor notebook ke direktori lain saat membandingkan hasil.

## Preprocessing otomatis

```bash
python preprocessing/automate_dot1xx.py
```

Skrip membaca `house_price_raw.csv` dan menulis `train.csv`, `validation.csv`, `test.csv`, serta `encoder.joblib` ke `preprocessing/house_price_preprocessing/`. Gunakan `--input` dan `--output-dir` untuk mengganti kedua path.

Ketiga CSV berisi 133 fitur dan kolom target `price`. Transaksi berharga positif dibagi secara kronologis berdasarkan tanggal unik. Encoder lokasi dipelajari dari train untuk dipakai kembali pada validasi, test, dan inferensi.

| Partisi | Tanggal transaksi | Baris |
| --- | --- | ---: |
| Train | 2 Mei–19 Juni 2014 | 3.075 |
| Validasi | 20–29 Juni 2014 | 752 |
| Test | 30 Juni–10 Juli 2014 | 724 |

## GitHub Actions

Workflow `Preprocess house-price data` berjalan secara manual pada branch `main` dan saat data mentah, skrip, dependensi, atau konfigurasi workflow berubah. Setiap run yang berhasil menyediakan CSV dan encoder sebagai artefak `house-price-preprocessing`. Jika hasil preprocessing berubah, workflow memperbarui berkas terolah melalui commit di `main`.
