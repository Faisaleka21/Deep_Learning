# Panduan Lengkap Per Sel Kode: Self-Attention & Transformer

> **Sumber Notebook:** `self-attention_dan_transformer.ipynb`  
> **Isi:** Kode asli setiap sel, penjelasan maksud kode, ringkasan hasil, grafik, dan kesimpulan arti setiap gambar.

---

## TAHAP 1: LOAD DATA & EKSPLORASI DATA (EDA)

### Sel Kode 1 — Import Library & Membaca Dataset (Cell 2)

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Membaca dataset
df = pd.read_csv("PRDECT-ID%20Dataset.csv")

print("Jumlah data:", len(df))
print("\nNama kolom:")
print(df.columns.tolist())

print("\nContoh data:")
display(df.head())

print("\nDistribusi sentimen:")
print(df["Sentiment"].value_counts())
```

- **Maksud Kode:** Memanggil 3 library dasar Python: `pandas` (mengolah tabel data), `numpy` (hitungan array/matematika), dan `matplotlib.pyplot` (membuat grafik). Lalu membaca file `PRDECT-ID Dataset.csv` dan menampilkan jumlah data, nama kolom, 5 baris pertama, serta jumlah masing-masing sentimen.
- **Ringkasan Hasil:** Dataset berhasil dimuat dengan **5.400 data** dan **11 kolom**. Distribusi sentimen awal: **2.821 Negative** dan **2.579 Positive**.

---

### Sel Kode 2 — Rancangan Awal Pembersihan (Di-comment) (Cell 4)

```python
# # Mengambil kolom yang diperlukan
# data = df[["Customer Review", "Sentiment"]].copy()

# # Menghapus data kosong
# data = data.dropna()

# # Menghapus duplikasi
# data = data.drop_duplicates()

# print(data.head())
# print(data["Sentiment"].value_counts())
```

- **Maksud Kode:** Berisi draf awal untuk mengambil kolom `Customer Review` & `Sentiment`, menghapus data kosong, dan menghapus duplikat. Karena diberi tanda `#`, kode ini tidak dijalankan (pembersihannya dilakukan di Tahap 2).
- **Ringkasan Hasil:** Tidak ada output (kode dilewati).

---

### Sel Kode 3 — Cek Kondisi & Kualitas Data (EDA 1.1) (Cell 7)

```python
# Informasi dataset
print("Jumlah data:", len(df))

print("\nInformasi dataset:")
df.info()

print("\nJumlah data kosong:")
print(df.isnull().sum())

print("\nJumlah data duplikat:")
print(df.duplicated().sum())

print("\nContoh data:")
display(df.head())
```

- **Maksud Kode:** Mengecek tipe data tiap kolom (`df.info()`), menghitung jumlah data kosong (`isnull().sum()`), dan menghitung jumlah baris duplikat (`duplicated().sum()`).
- **Ringkasan Hasil:** Semua 11 kolom terisi penuh (**0 data kosong**), tetapi ditemukan **7 data duplikat** yang nantinya perlu dihapus.

---

### Sel Kode 4 — Grafik Distribusi Sentimen (EDA 1.2) (Cell 9)

```python
plt.figure(figsize=(7, 5))

df["Sentiment"].value_counts().plot(
    kind="bar",
    rot=0
)

plt.title("Distribusi Sentimen")
plt.xlabel("Sentiment")
plt.ylabel("Jumlah Data")
plt.tight_layout()
plt.show()
```

- **Maksud Kode:** Menghitung jumlah masing-masing kelas sentimen lalu menggambarnya dalam bentuk grafik batang (`kind='bar'`).
- **Ringkasan Hasil:** Menampilkan grafik batang berwarna biru untuk kelas Negative (2.821) dan Positive (2.579).

![Sel Kode 4 — Grafik Distribusi Sentimen (EDA 1.2)](images/cell_9_img_1.png)

> **Jadi, dari gambar tersebut dapat dikatakan bahwa** dataset ini memiliki jumlah ulasan Negative dan Positive yang **hampir seimbang (balanced)**. Data ini sangat baik untuk melatih model AI karena model tidak akan berat sebelah.

---

### Sel Kode 5 — Hitung & Grafik Panjang Ulasan (EDA 1.3) (Cell 11)

```python
df["panjang_teks"] = data["Customer Review"].astype(str).apply(
    lambda x: len(x.split())
)

plt.figure(figsize=(8, 5))

plt.hist(df["panjang_teks"], bins=30)

plt.title("Distribusi Panjang Ulasan")
plt.xlabel("Jumlah Kata")
plt.ylabel("Frekuensi")

plt.tight_layout()
plt.show()

print(df["panjang_teks"].describe())
```

- **Maksud Kode:** Menghitung jumlah kata di setiap ulasan (`len(x.split())`), menggambarnya sebagai Histogram (`plt.hist`), dan menampilkan ringkasan statistik (`describe()`).
- **Ringkasan Hasil:** Rata-rata panjang ulasan hanya **16,2 kata**, median **12 kata**, 75% ulasan di bawah **20 kata**, dan terpanjang **184 kata**.

![Sel Kode 5 — Hitung & Grafik Panjang Ulasan (EDA 1.3)](images/cell_11_img_2.png)

> **Jadi, dari gambar tersebut dapat dikatakan bahwa** mayoritas ulasan pelanggan itu pendek (mengumpul di sebelah kiri). Karena itu, membatasi panjang input ke `MAX_LEN = 100` kata sudah lebih dari cukup dan efisien.

---

## TAHAP 2: PREPROCESSING & SPLIT DATA

### Sel Kode 6 — Pembersihan Teks (`clean_text`) (Cell 14)

```python
import re
import html

def clean_text(text):

    text = str(text)

    # Mengubah HTML entity
    text = html.unescape(text)

    # Menghapus URL
    text = re.sub(r"http\S+|www\S+", "", text)

    # Mengubah menjadi huruf kecil
    text = text.lower()

    # Menghapus karakter berulang berlebihan
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)

    # Menghapus spasi berlebihan
    text = re.sub(r"\s+", " ", text)

    return text.strip()


data["clean_review"] = data["Customer Review"].apply(clean_text)

display(
    data[["Customer Review", "clean_review", "Sentiment"]].head(10)
)
```

- **Maksud Kode:** Membuat fungsi `clean_text()` untuk mengubah HTML entity, menghapus link/URL, mengubah huruf jadi kecil semua (`lower()`), memotong huruf berulang berlebihan (misal `bagussss` → `baguss`), dan merapikan spasi. Kata seperti *tidak*, *gak*, *belum* **tidak dihapus** agar makna sentimen tidak terbalik.
- **Ringkasan Hasil:** Terbentuk kolom baru `clean_review` yang lebih rapi dan seragam.

---

### Sel Kode 7 — Hapus Data Kosong & Duplikat (Cell 18)

```python
data = data.dropna(subset=["clean_review", "Sentiment"])

data = data[
    data["clean_review"].str.strip() != ""
]

data = data.drop_duplicates(
    subset=["clean_review", "Sentiment"]
)

data = data.reset_index(drop=True)

print("Jumlah data setelah preprocessing:", len(data))
```

- **Maksud Kode:** Menghapus baris yang teksnya kosong setelah dibersihkan serta menghapus ulasan yang kembar (`drop_duplicates`), lalu mereset indeks.
- **Ringkasan Hasil:** Jumlah data bersih setelah preprocessing menjadi **5.282 data** (berkurang 118 data dari 5.400).

---

### Sel Kode 8 — Periksa Ulang Label Sentimen (Cell 20)

```python
print(data["Sentiment"].value_counts())
print("\nLabel unik:", data["Sentiment"].unique())
```

- **Maksud Kode:** Mengecek kembali jumlah masing-masing kelas sentimen setelah duplikat dihapus.
- **Ringkasan Hasil:** Tersisa **2.746 Negative** dan **2.536 Positive** (tetap seimbang).

---

### Sel Kode 9 — Label Encoding & Pembagian Data (Split Data) (Cell 22)

```python
# - Training: 70%
# - Validation: 10%
# - Testing: 20%

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Input dan target
X = data["clean_review"].values
y = data["Sentiment"].str.strip().str.lower().values

# Mengubah label menjadi angka
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

print("Mapping label:")
for i, label in enumerate(label_encoder.classes_):
    print(label, "=", i)

# Split training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Split training dan validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train,
    test_size=0.125,
    random_state=42,
    stratify=y_train
)

print("\nJumlah data:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))
```

- **Maksud Kode:** Mengubah label teks menjadi angka menggunakan `LabelEncoder` (`negative = 0`, `positive = 1`), lalu membagi data dengan `train_test_split` (`stratify=y` agar proporsi kelas tetap sama).
- **Ringkasan Hasil:** Data terbagi menjadi: **Training = 3.696 (70%)**, **Validation = 529 (10%)**, dan **Testing = 1.057 (20%)**.

---

## TAHAP 3: TOKENISASI & EMBEDDING

### Sel Kode 10 — Tokenisasi (`TextVectorization`) (Cell 25)

```python
import tensorflow as tf

# Parameter
MAX_VOCAB = 15000
MAX_LEN = 100
D_MODEL = 64

# Membuat tokenizer
vectorizer = tf.keras.layers.TextVectorization(
    max_tokens=MAX_VOCAB,
    output_mode="int",
    output_sequence_length=MAX_LEN,
    standardize="lower_and_strip_punctuation"
)

# Tokenizer hanya belajar dari data training
vectorizer.adapt(X_train)

# Mengubah teks menjadi angka
X_train_seq = vectorizer(X_train)
X_val_seq = vectorizer(X_val)
X_test_seq = vectorizer(X_test)

print("Contoh teks:")
print(X_train[0])

print("\nHasil tokenisasi:")
print(X_train_seq[0].numpy())

print("\nVocabulary:", len(vectorizer.get_vocabulary()))
```

- **Maksud Kode:** Membuat kamus kata (maksimal 15.000 kata) hanya dari data Training (`vectorizer.adapt(X_train)`), lalu mengubah setiap kalimat menjadi deretan 100 angka ID (`MAX_LEN = 100`).
- **Ringkasan Hasil:** Ditemukan **8.100 kata unik** (`Vocabulary: 8100`). Contoh teks `lama prosesnya` menjadi `[64, 895, 0, 0, ...]` — angka `64` & `895` adalah ID kata, sedangkan 98 angka `0` di belakang adalah **Padding** (ganjalan agar panjangnya pas 100).

---

### Sel Kode 11 — Membuat Layer Embedding (Cell 27)

```python
embedding_layer = tf.keras.layers.Embedding(
    input_dim=len(vectorizer.get_vocabulary()),
    output_dim=D_MODEL,
    mask_zero=True
)
```

- **Maksud Kode:** Membuat layer `Embedding` yang mengubah setiap ID kata menjadi vektor berukuran **64 angka desimal** (`D_MODEL = 64`) sebagai 'koordinat makna kata'. `mask_zero=True` memberi tahu model agar mengabaikan angka 0 (padding).
- **Ringkasan Hasil:** Layer embedding siap digunakan (memiliki `8.100 × 64 = 518.400` parameter).

---

## TAHAP 4: MEMBANGUN & MELATIH MODEL SELF-ATTENTION

### Sel Kode 12 — Custom Layer `SelfAttention` (Cell 30)

```python
class SelfAttention(tf.keras.layers.Layer):

    def __init__(self, d_model):
        super().__init__()

        self.W_Q = tf.keras.layers.Dense(d_model)
        self.W_K = tf.keras.layers.Dense(d_model)
        self.W_V = tf.keras.layers.Dense(d_model)

    def call(self, inputs):

        x, token_ids = inputs

        # Menghasilkan Q, K, V
        Q = self.W_Q(x)
        K = self.W_K(x)
        V = self.W_V(x)

        # Menghitung Attention Scores
        scores = tf.matmul(
            Q, K, transpose_b=True
        )

        # Scaling
        d_k = tf.cast(
            tf.shape(K)[-1], tf.float32
        )

        scaled_scores = scores / tf.math.sqrt(d_k)

        # Masking padding
        valid_tokens = tf.not_equal(token_ids, 0)

        scaled_scores = tf.where(
            valid_tokens[:, tf.newaxis, :],
            scaled_scores,
            tf.cast(-1e9, scaled_scores.dtype)
        )

        # Softmax
        attention_weights = tf.nn.softmax(
            scaled_scores, axis=-1
        )

        # Output Attention
        output = tf.matmul(attention_weights, V)

        return output, attention_weights
```

- **Maksud Kode:** Membangun rumus inti Self-Attention: membuat proyeksi **Query (Q)**, **Key (K)**, dan **Value (V)**, menghitung skor kemiripan (`Q × K`), melakukan *scaling* (`/ sqrt(d_k)`), menutupi posisi padding dengan `-1e9`, lalu menerapkan `softmax` dan mengalikannya dengan `V`.
- **Ringkasan Hasil:** Menghasilkan `output` (representasi konteks) dan `attention_weights` (bobot perhatian untuk Heatmap).

---

### Sel Kode 13 — Custom Layer `MaskedAveragePooling1D` (Cell 32)

```python
class MaskedAveragePooling1D(tf.keras.layers.Layer):

    def call(self, inputs):

        x, token_ids = inputs

        mask = tf.cast(
            tf.not_equal(token_ids, 0),
            x.dtype
        )

        mask = tf.expand_dims(mask, axis=-1)

        total = tf.reduce_sum(x * mask, axis=1)

        count = tf.reduce_sum(mask, axis=1)

        return total / tf.maximum(count, 1.0)
```

- **Maksud Kode:** Merata-ratakan vektor seluruh kata yang valid (mengabaikan padding 0) menjadi 1 vektor ringkasan kalimat berukuran 64 angka.
- **Ringkasan Hasil:** Mengubah bentuk data dari 3D `(batch, 100, 64)` menjadi 2D `(batch, 64)` agar bisa masuk ke lapisan klasifikasi.

---

### Sel Kode 14 — Arsitektur Lengkap Model Self-Attention (Cell 34)

```python
def build_self_attention_model():

    text_input = tf.keras.Input(
        shape=(),
        dtype=tf.string,
        name="review"
    )

    # Tokenisasi
    token_ids = vectorizer(text_input)

    # Embedding
    x = tf.keras.layers.Embedding(
        len(vectorizer.get_vocabulary()),
        D_MODEL,
        mask_zero=True
    )(token_ids)

    # Self-Attention
    attention_layer = SelfAttention(D_MODEL)

    attention_output, attention_weights = attention_layer(
        [x, token_ids]
    )

    # Pooling
    x = MaskedAveragePooling1D()(
        [attention_output, token_ids]
    )

    # Klasifikasi
    x = tf.keras.layers.Dropout(0.3)(x)

    x = tf.keras.layers.Dense(
        32, activation="relu"
    )(x)

    output = tf.keras.layers.Dense(
        1, activation="sigmoid"
    )(x)

    model = tf.keras.Model(
        text_input, output
    )

    # Model khusus visualisasi Attention
    attention_model = tf.keras.Model(
        text_input, attention_weights
    )

    return model, attention_model


self_attention_model, self_attention_visualizer = (
    build_self_attention_model()
)

self_attention_model.summary()
```

- **Maksud Kode:** Menyusun alur model: `Input` → `Tokenisasi` → `Embedding` → `SelfAttention` → `MaskedAveragePooling1D` → `Dropout(0.3)` → `Dense(32, relu)` → `Dense(1, sigmoid)`. Juga membuat `self_attention_visualizer` khusus untuk melihat bobot attention.
- **Ringkasan Hasil:** Total parameter model Self-Attention: **532.993 parameter** (2,03 MB).

---

### Sel Kode 15 — Kompilasi Model Self-Attention (Cell 37)

```python
self_attention_model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="binary_crossentropy",

    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)
```

- **Maksud Kode:** Mengatur optimizer `Adam(learning_rate=0.001)`, fungsi loss `binary_crossentropy` (karena 2 kelas), serta metrik `accuracy`, `precision`, dan `recall`.
- **Ringkasan Hasil:** Model siap dilatih.

---

### Sel Kode 16 — Menghitung `class_weights` (Cell 39)

```python
from sklearn.utils.class_weight import compute_class_weight

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = dict(zip(classes, weights))

print("Class weights:", class_weights)
```

- **Maksud Kode:** Menghitung bobot penyeimbang kelas agar kesalahan pada kelas yang jumlahnya sedikit lebih kecil (Positive) diberi penalti sedikit lebih besar.
- **Ringkasan Hasil:** Bobot kelas: `{0 (Negative): 0.962, 1 (Positive): 1.041}`.

---

### Sel Kode 17 — Training Model Self-Attention (Cell 41)

```python
import time

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )
]

start_time = time.time()

history_self = self_attention_model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=14,
    batch_size=32,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

self_attention_time = time.time() - start_time

print("Waktu training:", self_attention_time, "detik")
```

- **Maksud Kode:** Melatih model maksimal 14 epoch (`batch_size=32`) dengan `EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)`.
- **Ringkasan Hasil:** Training berhenti di **Epoch ke-4** dalam waktu **20,20 detik**. Titik terbaik tercapai di **Epoch ke-1** (`val_loss = 0.1957`, `val_accuracy = 92,82%`), lalu bobot terbaik otomatis dikembalikan.

---

### Sel Kode 18 — Grafik Training Self-Attention (Cell 43)

```python
def plot_history(history, title):

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)

    plt.plot(history.history["accuracy"], label="Train")
    plt.plot(history.history["val_accuracy"], label="Validation")

    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)

    plt.plot(history.history["loss"], label="Train")
    plt.plot(history.history["val_loss"], label="Validation")

    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


plot_history(history_self, "Training Self-Attention")
```

- **Maksud Kode:** Membuat fungsi `plot_history()` untuk menggambar kurva **Accuracy** (kiri) dan **Loss** (kanan). **Garis Biru = Train**, **Garis Oranye = Validation**.
- **Ringkasan Hasil:** Menampilkan perkembangan akurasi dan loss dari Epoch 1 sampai Epoch 4.

![Sel Kode 18 — Grafik Training Self-Attention](images/cell_43_img_3.png)

> **Jadi, dari gambar tersebut dapat dikatakan bahwa** model Self-Attention sangat cepat belajar, tetapi mulai mengalami **overfitting** sejak Epoch ke-2 (garis biru terus membaik sampai ~99,8%, namun garis oranye Loss malah naik dari 0,19 ke 0,29). Berkat `EarlyStopping`, model akhir tetap **baik** karena memakai bobot terbaik dari Epoch ke-1.

---

## TAHAP 5: MEMBANGUN & MELATIH MODEL TRANSFORMER ENCODER

### Sel Kode 19 — Custom Layer `PositionalEmbedding` (Cell 46)

```python
class PositionalEmbedding(tf.keras.layers.Layer):

    def __init__(self, max_len, d_model):
        super().__init__()

        self.position_embedding = tf.keras.layers.Embedding(
            input_dim=max_len,
            output_dim=d_model
        )

    def call(self, inputs):

        x, token_ids = inputs

        positions = tf.range(
            start=0,
            limit=tf.shape(token_ids)[1],
            delta=1
        )

        position_vectors = self.position_embedding(positions)

        return x + position_vectors
```

- **Maksud Kode:** Memberikan informasi urutan posisi kata (0 sampai 99) dan menjumlahkannya dengan vektor Embedding. Ini yang membuat Transformer tahu urutan kata, berbeda dengan Self-Attention biasa.
- **Ringkasan Hasil:** Menambah 6.400 parameter (`100 × 64`) untuk merepresentasikan posisi kata.

---

### Sel Kode 20 — Custom Layer `TransformerEncoder` (Cell 48)

```python
class TransformerEncoder(tf.keras.layers.Layer):

    def __init__(self, d_model, num_heads, ff_dim):
        super().__init__()

        self.attention = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads
        )

        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(
                ff_dim, activation="relu"
            ),

            tf.keras.layers.Dense(d_model)
        ])

        self.norm1 = tf.keras.layers.LayerNormalization()
        self.norm2 = tf.keras.layers.LayerNormalization()

        self.dropout1 = tf.keras.layers.Dropout(0.1)
        self.dropout2 = tf.keras.layers.Dropout(0.1)

    def call(self, inputs, training=False):

        x, token_ids = inputs

        # Masking padding
        valid_tokens = tf.not_equal(token_ids, 0)

        attention_mask = valid_tokens[:, tf.newaxis, :]

        # Multi-Head Self-Attention
        attention_output, attention_scores = self.attention(
            query=x,
            key=x,
            value=x,
            attention_mask=attention_mask,
            return_attention_scores=True,
            training=training
        )

        # Residual + Normalization
        x = self.norm1(
            x + self.dropout1(
                attention_output,
                training=training
            )
        )

        # Feed Forward Network
        ffn_output = self.ffn(x)

        # Residual + Normalization
        output = self.norm2(
            x + self.dropout2(
                ffn_output,
                training=training
            )
        )

        return output, attention_scores
```

- **Maksud Kode:** Membangun 1 blok Transformer lengkap: `MultiHeadAttention` (4 heads / 4 sudut pandang paralel), `Residual Connection` (`x + output`), `LayerNormalization`, `Dropout(0.1)`, dan `Feed Forward Network` (`Dense 128 ReLU` → `Dense 64`).
- **Ringkasan Hasil:** Menghasilkan representasi kalimat yang lebih kaya serta `attention_scores` dari 4 head.

---

### Sel Kode 21 — Arsitektur Lengkap Model Transformer (Cell 50)

```python
def build_transformer_model():

    text_input = tf.keras.Input(
        shape=(),
        dtype=tf.string,
        name="review"
    )

    # Tokenisasi
    token_ids = vectorizer(text_input)

    # Embedding
    x = tf.keras.layers.Embedding(
        len(vectorizer.get_vocabulary()),
        D_MODEL,
        mask_zero=True
    )(token_ids)

    # Positional Embedding
    x = PositionalEmbedding(
        MAX_LEN, D_MODEL
    )([x, token_ids])

    # Transformer Encoder
    encoder = TransformerEncoder(
        d_model=64,
        num_heads=4,
        ff_dim=128
    )

    x, attention_scores = encoder(
        [x, token_ids]
    )

    # Pooling
    x = MaskedAveragePooling1D()(
        [x, token_ids]
    )

    # Klasifikasi
    x = tf.keras.layers.Dropout(0.3)(x)

    x = tf.keras.layers.Dense(
        32, activation="relu"
    )(x)

    output = tf.keras.layers.Dense(
        1, activation="sigmoid"
    )(x)

    model = tf.keras.Model(
        text_input, output
    )

    # Model visualisasi Attention
    attention_model = tf.keras.Model(
        text_input, attention_scores
    )

    return model, attention_model


transformer_model, transformer_visualizer = (
    build_transformer_model()
)

transformer_model.summary()
```

- **Maksud Kode:** Menyusun alur: `Input` → `Tokenisasi` → `Embedding` → `PositionalEmbedding` → `TransformerEncoder` → `MaskedAveragePooling1D` → `Dropout(0.3)` → `Dense(32, relu)` → `Dense(1, sigmoid)`.
- **Ringkasan Hasil:** Total parameter model Transformer: **560.385 parameter** (2,14 MB).

---

### Sel Kode 22 — Kompilasi Model Transformer (Cell 53)

```python
transformer_model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="binary_crossentropy",

    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)
```

- **Maksud Kode:** Menggunakan pengaturan kompilasi yang sama persis dengan Self-Attention (`Adam lr=0.001`, `binary_crossentropy`) agar perbandingan adil.
- **Ringkasan Hasil:** Model Transformer siap dilatih.

---

### Sel Kode 23 — Training Model Transformer (Cell 55)

```python
tf.keras.utils.set_random_seed(42)

callbacks_transformer = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )
]

start_time = time.time()

history_transformer = transformer_model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=32,
    class_weight=class_weights,
    callbacks=callbacks_transformer,
    verbose=1
)

transformer_time = time.time() - start_time

print("Waktu training:", transformer_time, "detik")
```

- **Maksud Kode:** Melatih model maksimal 15 epoch dengan `seed=42` dan `EarlyStopping(patience=3, restore_best_weights=True)`.
- **Ringkasan Hasil:** Berhenti di **Epoch ke-4** dalam waktu **64,27 detik** (3× lebih lama dari Self-Attention). Bobot terbaik diambil dari **Epoch ke-1** (`val_loss = 0.1959`, `val_accuracy = 92,63%`).

---

### Sel Kode 24 — Grafik Training Transformer Encoder (Cell 57)

```python
plot_history(
    history_transformer,
    "Training Transformer Encoder"
)
```

- **Maksud Kode:** Memanggil `plot_history()` untuk menampilkan kurva Accuracy dan Loss model Transformer.
- **Ringkasan Hasil:** Menampilkan kurva Train (biru) dan Validation (oranye) selama 4 epoch.

![Sel Kode 24 — Grafik Training Transformer Encoder](images/cell_57_img_4.png)

> **Jadi, dari gambar tersebut dapat dikatakan bahwa** model Transformer mengalami **overfitting yang lebih tajam** setelah Epoch ke-1 (garis oranye Accuracy turun ke 88,47% dan Loss melonjak ke 0,43). Untungnya `EarlyStopping` menyelamatkan model dengan mengembalikan bobot optimal dari Epoch ke-1.

---

## TAHAP 6: EVALUASI, PERBANDINGAN & VISUALISASI HEATMAP

### Sel Kode 25 — Import Metrik Evaluasi (`sklearn.metrics`) (Cell 59)

```python
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
```

- **Maksud Kode:** Mengimpor fungsi evaluasi: `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `classification_report`, dan `confusion_matrix`.
- **Ringkasan Hasil:** Library evaluasi siap digunakan.

---

### Sel Kode 26 — Membuat Fungsi `evaluate_model()` (Cell 61)

```python
def evaluate_model(model, X_test, y_test, model_name):

    # Prediksi probabilitas
    probabilities = model.predict(
        X_test,
        verbose=0
    ).ravel()

    # Mengubah probabilitas menjadi kelas
    predictions = (probabilities >= 0.5).astype(int)

    # Menghitung metrik
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test, predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test, predictions,
        zero_division=0
    )

    print("=" * 50)
    print("EVALUASI:", model_name)
    print("=" * 50)

    print("Accuracy :", accuracy)
    print("Precision:", precision)
    print("Recall   :", recall)
    print("F1-Score :", f1)

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=label_encoder.classes_,
            zero_division=0
        )
    )

    # Confusion Matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    display_cm = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=label_encoder.classes_
    )

    display_cm.plot(cmap="Blues")

    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.show()

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    }
```

- **Maksud Kode:** Membuat fungsi standar untuk menguji model pada 1.057 data Testing: menghitung probabilitas, mengubah `>= 0.5` jadi Positif (1) dan `< 0.5` jadi Negatif (0), mencetak metrik, serta menggambar Confusion Matrix.
- **Ringkasan Hasil:** Fungsi evaluasi siap dipanggil untuk kedua model.

---

### Sel Kode 27 — Evaluasi Self-Attention & Transformer Encoder (Cell 63)

```python
# Self Attention

result_self = evaluate_model(
    self_attention_model,
    X_test,
    y_test,
    "Self-Attention"
)

# Transformer

result_transformer = evaluate_model(
    transformer_model,
    X_test,
    y_test,
    "Transformer Encoder"
)
```

- **Maksud Kode:** Menjalankan `evaluate_model()` untuk kedua model pada data Testing (`X_test`, `y_test`).
- **Ringkasan Hasil:** - **Self-Attention**: Accuracy **93,76%**, Precision **95,46%**, Recall **91,32%**, F1-Score **93,35%** (Benar: 991, Salah: 66).
- **Transformer Encoder**: Accuracy **94,51%**, Precision **92,28%**, Recall **96,65%**, F1-Score **94,41%** (Benar: 999, Salah: 58).

![Confusion Matrix Self-Attention](images/cell_63_img_5.png)

![Confusion Matrix Transformer Encoder](images/cell_63_img_6.png)

> **Jadi, dari kedua Confusion Matrix tersebut dapat dikatakan bahwa** kedua model sama-sama **sangat baik** (kotak biru tua terkumpul di diagonal tebakan benar). **Transformer Encoder lebih unggul secara keseluruhan** karena total kesalahannya lebih sedikit (58 vs 66) dan sangat jago menangkap ulasan Positif (Recall 96,65%), sedangkan **Self-Attention** lebih unggul dalam ketelitian tebakan positif (Precision 95,46%).

---

### Sel Kode 28 — Tabel & Grafik Perbandingan Model (Cell 65)

```python
results = pd.DataFrame([
    result_self,
    result_transformer
])

print("PERBANDINGAN MODEL")
display(results)

# Waktu Training
results["Training Time (s)"] = [
    self_attention_time,
    transformer_time
]

display(results)

# Visualisasi perbandingan
print('\nVISUALISASI PERBANDINGAN')
metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score"
]

results.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(10, 5),
    ylim=(0, 1)
)

plt.title("Perbandingan Performa Self-Attention dan Transformer")
plt.ylabel("Score")
plt.xlabel("Model")
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()
```

- **Maksud Kode:** Menggabungkan hasil evaluasi dan waktu training kedua model ke dalam satu tabel `DataFrame`, lalu menggambar grafik batang perbandingan (Biru = Accuracy, Oranye = Precision, Hijau = Recall, Merah = F1-Score).
- **Ringkasan Hasil:** Transformer unggul di Accuracy (94,51%), Recall (96,65%), dan F1-Score (94,41%), namun butuh 64,27 detik. Self-Attention unggul di Precision (95,46%) dan jauh lebih cepat (20,20 detik).

![Sel Kode 28 — Tabel & Grafik Perbandingan Model](images/cell_65_img_7.png)

> **Jadi, dari gambar tersebut dapat dikatakan bahwa** jika mengutamakan performa terbaik secara keseluruhan, pilih **Transformer Encoder**; tetapi jika mengutamakan kecepatan training (3× lebih cepat) dengan performa yang tetap tinggi, **Self-Attention** sangat efisien.

---

### Sel Kode 29 — Visualisasi Heatmap Self-Attention (Cell 68)

```python
def visualize_self_attention(text, model):

    # Mengubah teks menjadi TensorFlow String Tensor
    text_tensor = tf.constant([str(text)], dtype=tf.string)

    # Tokenisasi
    token_ids = vectorizer(text_tensor).numpy()[0]

    vocab = vectorizer.get_vocabulary()

    # Mengambil token yang bukan padding
    valid_positions = np.where(token_ids != 0)[0]

    tokens = [
        vocab[token_ids[i]]
        for i in valid_positions
    ]

    # Mengambil Attention Weights
    weights = model(text_tensor, training=False).numpy()[0]

    # Mengambil bagian token yang valid
    weights = weights[
        np.ix_(valid_positions, valid_positions)
    ]

    # Visualisasi
    plt.figure(figsize=(10, 7))

    sns.heatmap(
        weights,
        xticklabels=tokens,
        yticklabels=tokens,
        cmap="Blues",
        annot=True,
        fmt=".2f"
    )

    plt.title("Self-Attention Heatmap")
    plt.xlabel("Key (Kata yang diperhatikan)")
    plt.ylabel("Query (Kata yang mencari informasi)")
    plt.tight_layout()
    plt.show()


sample_text = str(X_test[0])

print("Ulasan:", sample_text)

visualize_self_attention(
    sample_text,
    self_attention_visualizer
)
```

- **Maksud Kode:** Mengambil 1 contoh ulasan uji Negatif (`gak rapih bgt dalemnya, kayak gak di qc atau ntah karena diskon jadi barang yang agak rusak. cukup kecewa sih`), lalu memplot bobot perhatian antar kata (Sumbu Y = Query, Sumbu X = Key) dengan skala warna biru.
- **Ringkasan Hasil:** Kolom kata `kecewa` berwarna biru paling gelap (skor tertinggi **0,15** pada `kecewa → kecewa`, **0,10** pada `gak → kecewa`, dan **0,09** pada `rusak → kecewa`).

![Sel Kode 29 — Visualisasi Heatmap Self-Attention](images/cell_68_img_8.png)

> **Jadi, dari gambar tersebut dapat dikatakan bahwa** model Self-Attention **terbukti benar-benar fokus pada kata kunci negatif** (`kecewa`, `gak`, `rusak`) untuk mengambil keputusan sentimen, bukan menebak secara acak.

---

### Sel Kode 30 — Visualisasi Heatmap Transformer Multi-Head Attention (Cell 70)

```python
def visualize_transformer_attention(text, model):

    # Mengubah teks menjadi TensorFlow String Tensor
    text_tensor = tf.constant([str(text)], dtype=tf.string)

    # Tokenisasi
    token_ids = vectorizer(text_tensor).numpy()[0]

    vocab = vectorizer.get_vocabulary()

    # Mengambil token yang bukan padding
    valid_positions = np.where(token_ids != 0)[0]

    tokens = [
        vocab[token_ids[i]]
        for i in valid_positions
    ]

    # Mengambil Attention Scores
    scores = model(text_tensor, training=False).numpy()[0]

    # Rata-rata seluruh Attention Head
    weights = np.mean(scores, axis=0)

    # Mengambil bagian token yang valid
    weights = weights[
        np.ix_(valid_positions, valid_positions)
    ]

    # Visualisasi
    plt.figure(figsize=(10, 7))

    sns.heatmap(
        weights,
        xticklabels=tokens,
        yticklabels=tokens,
        cmap="Greens",
        annot=True,
        fmt=".2f"
    )

    plt.title("Transformer Multi-Head Attention Heatmap")
    plt.xlabel("Key (Kata yang diperhatikan)")
    plt.ylabel("Query (Kata yang mencari informasi)")
    plt.tight_layout()
    plt.show()


visualize_transformer_attention(
    sample_text,
    transformer_visualizer
)
```

- **Maksud Kode:** Memvisualisasikan bobot perhatian Transformer pada ulasan yang sama dengan merata-ratakan 4 Attention Head (`np.mean(scores, axis=0)`) menggunakan skala warna hijau.
- **Ringkasan Hasil:** Semua angka terlihat merata di **0,05** (rentang colorbar sangat sempit: `0,04985` – `0,05015`, karena `1 / 20 kata = 0,05`).

![Sel Kode 30 — Visualisasi Heatmap Transformer Multi-Head Attention](images/cell_70_img_9.png)

> **Jadi, dari gambar tersebut dapat dikatakan bahwa** perhatian Transformer terlihat merata bukan karena modelnya tidak belajar, melainkan karena **efek rata-rata dari 4 head yang berbeda** ditambah sinyal sentimen yang sudah kuat dibawa oleh `Embedding + PositionalEmbedding` melalui jalur pintas (*Residual Connection*) dan *FFN* di Epoch 1.

---

## RINGKASAN PERBANDINGAN ALUR: SELF-ATTENTION VS TRANSFORMER

| Tahap | Model Self-Attention | Model Transformer Encoder |
| :--- | :--- | :--- |
| **Preprocessing & Split** | 5.282 data (70% Train, 10% Val, 20% Test) | Sama |
| **Tokenisasi & Embedding** | `MAX_LEN=100`, Vocab 8.100, `D_MODEL=64` | Sama |
| **Urutan Kata** | Tidak ada | **Ada (`PositionalEmbedding`)** |
| **Attention** | Single-Head (1 sudut pandang) | **Multi-Head (4 sudut pandang)** |
| **Stabilisasi & FFN** | Tidak ada | **Ada (Residual, LayerNorm, FFN 128)** |
| **Jumlah Parameter** | 532.993 parameter | 560.385 parameter |
| **Waktu Training** | **20,20 detik (Lebih Cepat)** | 64,27 detik |
| **Hasil Testing** | Acc 93,76% · **Prec 95,46%** · Rec 91,32% · F1 93,35% | **Acc 94,51%** · Prec 92,28% · **Rec 96,65%** · **F1 94,41%** |
