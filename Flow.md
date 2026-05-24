# Penjelasan Proyek Realtime Object Measurement

## Gambaran Umum

Proyek ini adalah aplikasi pengolahan citra berbasis Python dan OpenCV untuk mengukur ukuran objek secara otomatis menggunakan kertas A4 sebagai acuan skala. Program dapat berjalan dalam 2 mode:

- Mode realtime dari webcam
- Mode gambar statis dari file

Ide utamanya adalah:

1. Program mencari area kertas A4 pada frame.
2. Kertas tersebut dijadikan bidang referensi ukuran nyata.
3. Gambar diproses ulang dengan perspective warp agar tampak tegak lurus.
4. Objek di atas kertas dideteksi.
5. Bentuk objek diklasifikasikan dan ukurannya dihitung dalam satuan cm.

Dengan pendekatan ini, ukuran objek tidak hanya dihitung dalam piksel, tetapi dikonversi ke ukuran dunia nyata berdasarkan ukuran A4.

## File Utama

### `ObjectMeasurement.py`

File ini berperan sebagai pengendali utama program. Tugas utamanya:

- Membaca argumen terminal seperti `--camera`, `--image`, `--brightness`, dan `--list-cameras`
- Menentukan sumber input, apakah dari webcam atau file gambar
- Membuka kamera atau membaca gambar
- Memanggil fungsi di `utlis.py` untuk:
  - mendeteksi kertas
  - melakukan warp perspektif
  - mendeteksi objek
  - menghitung ukuran objek
- Menampilkan hasil ke window OpenCV

### `utlis.py`

File ini berisi fungsi-fungsi pemrosesan citra dan logika pengukuran, seperti:

- Normalisasi pencahayaan
- Deteksi contour
- Deteksi area kertas A4
- Perspective transform
- Deteksi objek di atas kertas
- Klasifikasi bentuk objek
- Perhitungan panjang, lebar, diameter, dan luas
- Penggambaran anotasi hasil pengukuran

## Apa Saja yang Bisa Dilakukan Proyek Ini

Berikut kemampuan utama proyek ini:

- Mengambil input dari webcam secara realtime
- Mengambil input dari file gambar
- Menampilkan daftar kamera yang tersedia di Linux
- Memilih kamera berdasarkan index, path `/dev/video*`, atau nama kamera
- Mengatur brightness kamera melalui argumen program
- Mendeteksi kertas A4 secara otomatis sebagai referensi ukuran
- Menyesuaikan orientasi kertas, baik portrait maupun landscape
- Melakukan perspective warp agar bidang kertas menjadi lurus
- Mendeteksi objek yang berada di atas kertas
- Mengklasifikasikan bentuk objek seperti:
  - Circle
  - Triangle
  - Rectangle
  - Parallelogram
  - Quadrilateral
  - Object
- Mengukur dimensi objek dalam cm
- Menghitung luas objek dalam `cm^2`
- Menampilkan anotasi visual berupa:
  - outline objek
  - label bentuk
  - panjang sisi atau diameter
  - luas objek

## Konsep Dasar Pengukuran

Program menggunakan ukuran kertas A4 sebagai acuan:

- Lebar A4 = `21.0 cm`
- Tinggi A4 = `29.7 cm`

Di kode, skala dihitung dengan:

- `SCALE = 3`
- `PIXELS_PER_CM = SCALE * 10.0`
- berarti `1 cm` direpresentasikan sekitar `30 piksel`

Setelah kertas A4 ditemukan, gambar kertas diubah menjadi ukuran tetap berdasarkan skala tersebut. Dari sinilah ukuran objek bisa dikonversi dari piksel ke sentimeter.

## Cara Kerja Program

### 1. Inisialisasi dan pembacaan argumen

Saat program dijalankan, `ObjectMeasurement.py` membaca argumen input:

- `--camera` untuk memilih kamera
- `--image` untuk memakai gambar dari file
- `--brightness` untuk mengatur brightness webcam
- `--list-cameras` untuk menampilkan kamera yang tersedia

Jika tidak ada argumen `--image`, program menganggap input berasal dari webcam.

### 2. Menentukan sumber input

Program dapat bekerja dengan 2 sumber:

- Webcam realtime
- Gambar statis

Jika mode webcam aktif, program bisa:

- mendeteksi kamera yang tersedia
- memilih kamera default terbaik
- atau memilih kamera tertentu sesuai input user

Jika mode gambar aktif, program akan membaca file gambar menggunakan `cv2.imread()`.

### 3. Mengambil frame atau gambar

Pada mode webcam, program menjalankan loop:

- membaca frame dari kamera
- memproses frame satu per satu
- menampilkan hasil secara realtime

Pada mode gambar, program memakai salinan gambar yang sama untuk diproses.

### 4. Mendeteksi kertas A4

Langkah ini adalah bagian paling penting karena kertas A4 dipakai sebagai patokan skala.

Fungsi `detectPaperContour()` di `utlis.py` melakukan beberapa tahap:

1. Memperbaiki kualitas citra dengan `prepareDetectionImage()`
2. Menggunakan konversi warna LAB
3. Meningkatkan kontras kanal L dengan CLAHE
4. Menormalkan brightness bila terlalu terang
5. Mencari contour kandidat kertas
6. Membuat beberapa mask putih memakai:
   - HSV white mask
   - Otsu threshold
   - adaptive threshold
7. Menggabungkan hasil mask
8. Mencari bentuk 4 titik yang paling mirip bidang A4
9. Memilih kandidat terbaik berdasarkan:
   - rasio bidang yang mendekati rasio A4
   - luas area yang cukup besar

Jika kertas tidak ditemukan, program akan menampilkan pesan:

`Paper not detected. Reduce glare or lower --brightness.`

### 5. Menentukan orientasi kertas

Setelah kertas berhasil ditemukan, program menghitung ukuran sisi bidang tersebut dengan `getQuadSize()`.

Jika lebar bidang lebih besar dari tinggi, program menganggap orientasi kertas adalah landscape. Jika tidak, program menganggap portrait.

Ini penting agar ukuran warp sesuai orientasi kertas yang terdeteksi.

### 6. Melakukan perspective warp

Setelah contour kertas ditemukan, fungsi `warpImg()` dipakai untuk:

- mengurutkan 4 titik sudut kertas
- membentuk matriks transformasi perspektif
- meratakan tampilan kertas agar terlihat lurus dari atas
- memotong sedikit tepi gambar menggunakan `pad`

Hasil tahap ini adalah citra baru berisi area kertas yang sudah terkalibrasi.

### 7. Mendeteksi objek di atas kertas

Pada citra hasil warp, program memanggil `detectMeasuredObjects()`.

Prosesnya adalah:

1. Menentukan batas minimum area objek dalam `cm^2`
2. Mengubah batas tersebut ke satuan piksel
3. Membuat object mask dengan `_createObjectMask()`
4. Melakukan grayscale dan blur
5. Menggunakan operasi `blackhat` untuk menonjolkan objek terhadap latar
6. Melakukan threshold, closing, dan erosi
7. Mencari contour objek dengan `getContours()`
8. Menghapus contour yang menyentuh tepi agar hasil lebih stabil
9. Memperhalus contour dengan mask melalui `_refineContourWithMask()`

### 8. Mengklasifikasikan bentuk objek

Setelah contour objek didapat, fungsi `classifyMeasuredObject()` digunakan untuk mengenali bentuknya.

Logika umumnya:

- Membuat convex hull dari contour
- Menghitung luas dan perimeter
- Melakukan polygon approximation
- Menghitung circularity untuk membedakan lingkaran dengan bentuk lain

Hasil klasifikasi:

- Jika circularity tinggi dan titik cukup banyak -> `Circle`
- Jika jumlah titik 3 -> `Triangle`
- Jika jumlah titik 4:
  - sudut mendekati 90 derajat -> `Rectangle`
  - sisi berlawanan sejajar -> `Parallelogram`
  - selain itu -> `Quadrilateral`
- Jika jumlah titik lebih banyak -> tetap diukur menggunakan bounding rectangle

### 9. Menghitung ukuran objek

Ukuran dihitung berdasarkan `pixels_per_cm`.

Contoh perhitungan:

- Panjang sisi = jarak antar titik / `pixels_per_cm`
- Diameter lingkaran = `2 x radius / pixels_per_cm`
- Luas objek = `contour_area / (pixels_per_cm^2)`

Strategi pengukuran per bentuk:

- `Circle` -> diameter
- `Triangle` -> panjang semua sisi utama
- `Rectangle` -> panjang dan lebar
- `Parallelogram` atau `Quadrilateral` -> dua sisi utama yang berdekatan
- Bentuk lain -> diukur dengan minimum area rectangle

### 10. Menampilkan hasil ke layar

Fungsi `drawMeasuredObject()` bertugas menggambar:

- garis outline objek
- panah dimensi
- teks ukuran dalam cm
- nama bentuk
- luas dalam `cm^2`

Program menampilkan dua window:

- `Original` -> frame asli
- `A4` -> hasil warp dan anotasi pengukuran

### 11. Menghentikan program

Program berhenti jika:

- tombol `q` ditekan
- tombol `Esc` ditekan
- kamera gagal membaca frame
- mode gambar menerima input tombol setelah hasil tampil

## Flow Chart Cara Kerja

```mermaid
flowchart TD
    A[Mulai Program] --> B[Baca argumen input]
    B --> C{Pakai webcam atau file gambar?}

    C -->|Webcam| D[Deteksi atau pilih kamera]
    C -->|Gambar| E[Baca file gambar]

    D --> F[Ambil frame]
    E --> G[Salin gambar untuk diproses]
    F --> H[Deteksi kertas A4]
    G --> H

    H --> I{Kertas A4 terdeteksi?}
    I -->|Tidak| J[Tampilkan pesan gagal deteksi]
    J --> K[Tampilkan window Original]
    K --> L{Keluar?}
    L -->|Tidak| F
    L -->|Ya| Z[Selesai]

    I -->|Ya| M[Hitung orientasi dan ukuran warp]
    M --> N[Perspective warp area kertas]
    N --> O[Deteksi objek pada hasil warp]
    O --> P{Ada objek terdeteksi?}

    P -->|Tidak| Q[Tampilkan hasil warp tanpa anotasi]
    P -->|Ya| R[Klasifikasi bentuk objek]
    R --> S[Hitung dimensi dan luas]
    S --> T[Gambar anotasi pengukuran]
    T --> U[Tampilkan window A4]
    Q --> U

    U --> V[Tampilkan window Original]
    V --> W{Input berikutnya?}
    W -->|Webcam| F
    W -->|Gambar statis| X[Tunggu tombol]
    X --> Z
```

## Ringkasan Alur Singkat

Secara sederhana, alur kerja proyek ini adalah:

1. Ambil gambar dari webcam atau file
2. Cari kertas A4 sebagai acuan ukuran
3. Luruskan bidang kertas dengan perspective transform
4. Deteksi objek di atas kertas
5. Kenali bentuk objek
6. Hitung ukuran dan luas objek dalam cm
7. Tampilkan hasil pengukuran ke layar

## Kelebihan Proyek

- Bisa dipakai secara realtime
- Bisa dipakai untuk pengujian dari gambar statis
- Sudah memiliki kalibrasi berbasis objek referensi nyata
- Dapat mengenali beberapa jenis bentuk
- Menampilkan ukuran dan luas secara langsung

## Batasan Proyek

Walaupun cukup baik, proyek ini tetap memiliki beberapa batasan:

- Sangat bergantung pada keberhasilan deteksi kertas A4
- Pencahayaan yang terlalu terang atau glare dapat mengganggu hasil
- Objek yang menyentuh tepi kertas atau tepi frame bisa gagal terdeteksi
- Objek yang bentuknya sangat tidak beraturan mungkin hanya diukur secara pendekatan
- Akurasi dipengaruhi oleh posisi kamera dan kualitas hasil warp

## Kesimpulan

Proyek ini adalah sistem pengukuran objek berbasis computer vision yang menggunakan kertas A4 sebagai referensi skala. Alur utamanya adalah mendeteksi kertas, meratakan perspektif, mendeteksi objek, mengklasifikasikan bentuknya, lalu menghitung ukuran nyata dalam sentimeter. Proyek ini cocok untuk pembelajaran pengolahan citra, object measurement, contour analysis, perspective transform, dan shape classification secara realtime.
