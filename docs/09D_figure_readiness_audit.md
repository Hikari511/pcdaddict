# 09D - Audit kesiapan evidence CBIR Batik Nitik

Audit lokal 26 November 2026. Unit analisis adalah sumber dalam split aktual. Direktori data dan hasil tersedia lokal dan diabaikan Git.

## Inventaris

Root: src/, docs/, data/, results/, .git/, .vscode/, .venv/, .gitignore dan arsip src.zip. Gunakan sumber aktif di src/. Dokumentasi protokol: docs/preprocessing_pipeline.md. Data mentah: data/raw/Batik Nitik 960.zip dan salinan extracted/ dengan 960 JPG serta PDF metadata bilingual. Dari JPG, 720 adalah rotasi. Manifest memuat 240 sumber. Kelas yang dikeluarkan menurut include_pilot: Sekar Jeruk.

### Kode aktif

- 01_inspect_image.py
- 02_audit_dataset.py
- 03_validate_query_gallery.py
- 04_baseline_cbir.py
- 04c_evaluate_clean_baseline.py
- 04d_inspect_clean_results.py
- 05b_evaluate_blur_all.py
- 06a_analyze_rank_shift.py
- 06b_audit_blur_ranking.py
- 06c_check_pilot_consistency.py
- 06d_inspect_lbp_histogram.py
- 06e_check_lbp_collapse.py
- 07a_test_lbp_spatial.py
- 07b_evaluate_lbp_spatial.py
- 07c_audit_spatial_top1.py
- 08a_analyze_hog_failures.py
- 08b_analyze_hog_margin.py
- 08c_analyze_hog_confusion.py
- 08d_visualize_hog_failures.py
- 09a_prepare_results_figures.py
- 09b_class_bootstrap.py
- image_features.py
- lbp_spatial_features.py

01-03 inspeksi, manifest dan split; 04 pilot, evaluasi bersih dan inspeksi; 05b evaluator blur; 06a-e pergeseran, audit ranking, konsistensi pilot dan diagnostik histogram; 07a-c validasi, evaluasi dan konsentrasi spatial; 08a-d kegagalan, margin, pasangan dan contoh HOG; 09a-b perbandingan dan bootstrap. image_features dan lbp_spatial_features menyediakan deskriptor.

### Seluruh CSV lokal

| Path | Baris data | Kolom sesuai urutan berkas |
|---|---:|---|
| data/processed/manifest_sources_v01.csv | 240 | relative_path, class_id, motif_name, source_id, sha256, duplicate_count, include_pilot |
| data/processed/query_gallery_splits_v01.csv | 944 | relative_path, class_id, motif_name, source_id, sha256, duplicate_count, include_pilot, round, role |
| results/backup_before_unification/baseline_clean_query_v01.csv | 472 | round, method, query_path, class_id, top1_path, p_at_1, ap_at_5, first_relevant_rank, margin |
| results/backup_before_unification/baseline_clean_ranking_v01.csv | 83544 | round, method, query_path, gallery_path, rank, distance, relevant |
| results/backup_before_unification/blur_query_v01.csv | 1888 | sigma, round, method, query_path, class_id, top1_path, p_at_1, ap_at_5, first_relevant_rank, margin |
| results/backup_before_unification/blur_ranking_v01.csv | 334176 | sigma, round, method, query_path, gallery_path, rank, distance, relevant |
| results/backup_before_unification/blur_summary_v01.csv | 8 | method, sigma, P@1, mAP@5, benar_benar, benar_salah, salah_benar, salah_salah, FTR |
| results/backup_before_unification/blur_transitions_v01.csv | 1888 | sigma, round, method, query_path, class_id, top1_path, p_at_1, ap_at_5, first_relevant_rank, margin, p_at_1_clean, ap_at_5_clean, first_relevant_rank_clean, margin_clean, transition |
| results/baseline_clean_query_v01.csv | 472 | round, method, query_path, class_id, top1_path, p_at_1, ap_at_5, first_relevant_rank, margin |
| results/baseline_clean_ranking_v01.csv | 83544 | round, method, query_path, gallery_path, rank, distance, relevant |
| results/blur_query_v01.csv | 1888 | sigma, round, method, query_path, class_id, top1_path, p_at_1, ap_at_5, first_relevant_rank, margin |
| results/blur_ranking_v01.csv | 334176 | sigma, round, method, query_path, gallery_path, rank, distance, relevant |
| results/blur_summary_v01.csv | 8 | method, sigma, P@1, mAP@5, benar_benar, benar_salah, salah_benar, salah_salah, FTR |
| results/blur_transitions_v01.csv | 1888 | sigma, round, method, query_path, class_id, top1_path, p_at_1, ap_at_5, first_relevant_rank, margin, p_at_1_clean, ap_at_5_clean, first_relevant_rank_clean, margin_clean, transition |
| results/class_bootstrap_ci_v01.csv | 24 | metric, method, sigma, estimate, ci_lower, ci_upper |
| results/comparison_three_descriptors_v01.csv | 12 | method, sigma, P@1, mAP@5, benar_benar, benar_salah, salah_benar, salah_salah, FTR, unique_top1, mean_abs_rank_shift, median_abs_rank_shift, max_abs_rank_shift, method_name |
| results/hog_class_failure_v01.csv | 59 | class_id, total_query, jumlah_gagal, median_margin_clean, failure_rate |
| results/hog_confusion_pairs_v01.csv | 23 | class_id, query_motif, top1_class_id, top1_motif, jumlah_kegagalan |
| results/hog_failed_queries_sigma3_v01.csv | 43 | sigma, round, method, query_path, class_id, top1_path, p_at_1, ap_at_5, first_relevant_rank, margin, p_at_1_clean, margin_clean, query_motif, top1_class_id, top1_motif |
| results/hog_failure_analysis_v01.csv | 708 | sigma, round, method, query_path, class_id, top1_path, p_at_1, ap_at_5, first_relevant_rank, margin, p_at_1_clean, margin_clean |
| results/hog_margin_quartiles_v01.csv | 4 | margin_group, total_query, jumlah_gagal, median_margin, failure_rate |
| results/lbp_spatial_query_v01.csv | 944 | sigma, round, method, query_path, class_id, top1_path, p_at_1, ap_at_5, first_relevant_rank, margin |
| results/lbp_spatial_ranking_v01.csv | 167088 | sigma, round, method, query_path, gallery_path, rank, distance, relevant |
| results/lbp_spatial_summary_v01.csv | 4 | method, sigma, P@1, mAP@5, benar_benar, benar_salah, salah_benar, salah_salah, FTR, unique_top1, mean_abs_rank_shift, median_abs_rank_shift, max_abs_rank_shift |
| results/lbp_spatial_transitions_v01.csv | 944 | sigma, round, method, query_path, class_id, top1_path, p_at_1, ap_at_5, first_relevant_rank, margin, p_at_1_clean, transition |

### Gambar hasil

- results/figures/comparison_ftr.png (2370 x 1468 px)
- results/figures/comparison_map_at_5.png (2370 x 1468 px)
- results/figures/comparison_p_at_1.png (2370 x 1468 px)
- results/figures/hog_confusion_examples_sigma3.png (2712 x 1383 px)

## Pemeriksaan evidence

- LOLOS | SHA-256 seluruh file sumber cocok dengan manifest
- LOLOS | 236 sumber aktif, 59 kelas dengan empat sumber unik dan hash aktif unik
- LOLOS | Metadata split identik dengan manifest aktif
- LOLOS | Empat round, tiap kelas satu query dan tiga gallery; setiap sumber sekali menjadi query
- LOLOS | Semua query dan gallery terdaftar dengan role dan round yang sesuai
- LOLOS | 3 metode x 4 sigma x 236 query, 177 gallery/rank unik per query, rank 1..177, 3 relevan
- LOLOS | Relevansi sama kelas, tanpa self-match, jarak finite dan terurut
- LOLOS | Identitas kelas query, Top-1 dan P@1 cocok dengan ranking
- LOLOS | AP@5, first relevant rank dan margin cocok dengan ranking
- LOLOS | Baseline dan sigma 0 HOG/Global cocok: query
- LOLOS | Baseline dan sigma 0 HOG/Global cocok: ranking

Tie jarak eksak antargallery (jumlah baris tambahan setelah jarak pertama dalam tiap ranking): 0. Pertahankan urutan rank tersimpan; evaluator mengurutkan berdasarkan jarak lalu path.

## Protokol dan batas interpretasi

Query dibaca grayscale OpenCV, resize INTER_AREA ke 128 x 128, lalu GaussianBlur kernel otomatis (0,0), sigmaX=sigmaY=1,2,3; sigma 0 melewati blur. Gallery memakai fitur sigma 0 untuk semua kondisi. CSV menyimpan satu sigma untuk kondisi query, tidak menyimpan sigma gallery per pasangan. Bukti gallery bersih berasal dari evaluator, bukan metadata per gambar. Empat round memakai sumber bergantian dalam kelas yang sama; jangan menganggapnya eksperimen independen. Generalisasi terbatas pada kelas, pembagian sumber, dan blur sintetis ini.

HOG 9 orientasi, sel 8 x 8, blok 2 x 2, L2-Hys, tanpa transform_sqrt, 8100 komponen. LBP uniform P=8 R=1, 10 bin L1. Spatial menghitung peta pada seluruh citra, membagi 16 region 32 x 32 menurut baris, menormalisasi per region, lalu menggabungkan 160 komponen. Cosine distance lebih kecil berarti lebih dekat.

04c dan 05b memakai extract_features yang mengembalikan vektor saja. Fungsi spatial mengulang langkah piksel yang sama dan mengembalikan histogram global dan spatial. Tidak ada API preprocessing bersama yang mengembalikan piksel/peta untuk plotting. Gunakan fungsi yang ada untuk vektor; untuk piksel, adaptasi loader 08d dalam skrip figure dan cocokkan vektor, histogram serta TRACE Brendhi sebelum memakai output. Catat versi pustaka, parameter, source path/hash dan seed dalam sidecar figure. Backup pra-unifikasi memiliki nama dan skema mirip tetapi urutan blur historis berbeda; jangan gabungkan dengan hasil aktif.

## Rencana implementasi

Semua nama di bawah adalah usulan. Gunakan folder keluaran baru results/figures/09D/ dengan stem fig01 sampai fig10, PNG/PDF dan CSV pendamping untuk nilai yang diplot. Untuk reproducibility, simpan pilihan kasus dan aturan seleksi sebelum menggambar.

| Figure dan skrip usulan di src/ | Input dan pekerjaan | Output dan kriteria validasi |
|---|---|---|
| 01_dataset.py - siap | Manifest aktif, split, JPG asli. Pilih kelas dengan aturan tetap, tampilkan contoh antarkelas dan empat source_id satu motif. | fig01_dataset dan daftar path, motif, kelas, hash; empat hash berbeda dalam kelas, tanpa rotasi. |
| 02_pipeline.py - siap | 03, 04c, 05b, 07b dan split. Gambar alur 59 kelas, 4 putaran, 59 query vs 177 gallery, blur hanya di cabang query, tiga deskriptor, cosine, ranking dan metrik. | fig02_pipeline; cocokkan jumlah, urutan resize-blur, dan cabang gallery bersih dengan kode. |
| 03_blur_profile.py - regenerasi piksel | Satu query aktual; render empat citra dan ambil baris y=64 pada grid 128 x 128 sesudah preprocessing. | fig03_blur_profile dan tabel sigma,x,intensitas; overlay lokasi garis, 128 titik per sigma, rentang grayscale dan skala identik. |
| 04_feature_maps.py - ekstraksi contoh | Piksel yang sama; hog(visualize=True) dengan parameter evaluator, peta LBP uniform serta overlay batas region 32 px. | fig04_feature_maps; cocokkan vektor HOG dan histogram dengan kedua modul; kode 0..9, jumlah per blok 1, total 16. Label skala HOG terpisah dari kode diskret. |
| 05_metrics_ci.py - siap untuk CI parsial | comparison_three_descriptors dan class_bootstrap_ci; tiga kurva tiap metrik. 09a sudah membuat tiga PNG titik/garis. 09b menyimpan 24 interval persentil 95% untuk P@1 dan AP@5, 10000 resampling 59 kelas, seed 42, empat query/kelas. | fig05_metrics dan tabel 12 kondisi. Cocokkan estimate dengan mean query; AP@5 membagi dengan 3 relevan. FTR = benar_salah / (benar_benar + benar_salah). Untuk CI FTR baru, resample kelas berpasangan dan hitung ulang rasio total tiap replikasi; dokumentasikan denominator nol. CI selisih yang dicetak 09b belum diarsipkan. |
| 06_top5.py - siap | Ranking blur/spatial, split/manifest dan JPG. Pilih query, round, metode tetap; ambil rank 1..5 pada sigma 0 dan 3; render query sesuai sigma dan semua gallery bersih. | fig06_top5 dan 10 baris per kasus; tampilkan motif, rank, cosine distance, relevansi. Top-1 cocok query CSV, label relevansi dari class_id. 08d hanya contoh kebingungan. |
| 07_rank_shift.py - agregasi CSV | Gabung ranking sigma dengan sigma 0 pada method,round,query_path,gallery_path. Untuk tiga gallery relevan definisikan delta=r_blur-r_clean; positif berarti memburuk. Untuk Kendall tau-b sejajarkan dua vektor rank seluruh 177 gallery berdasarkan path. | fig07_shift dan tabel shift/tau per query; 708 pasangan relevan dan 236 tau per kondisi, delta dalam [-176,176], abs=abs(delta); kontrol sigma 0 semuanya 0 dan tau=1. Bedakan tau atas urutan final dengan tau atas jarak bila ada ties. |
| 08_lbp_histograms.py - ekstraksi ulang | 06d/06e, raw, split, extract_features. Simpan histogram 10 bin setiap query/sigma, proporsi bin indeks 4, serta histogram bersih Sari Mulat 3 dan 4. Hitung cosine antarpasangan query pada sigma sama. | fig08_lbp dan tabel per sumber/pasangan; total bin=1, 236 histogram/kondisi dan 27730 pasangan unik tanpa diagonal. Pool 236 sumber di 06e adalah analisis deskriptif lintas putaran; verifikasi role dalam round jika menyebut gallery retrieval. |
| 09_top1_concentration.py - agregasi CSV | query CSV Global dan Spatial, top1_path join manifest. Tabulasi frekuensi per gambar dan per kelas hasil, terpisah menurut sigma/metode; sertakan kelas frekuensi nol. | fig09_top1 dan tabel jumlah/persen; total 236 per kondisi, agregasi kelas mempertahankan total, cocokkan jumlah path unik dengan hitungan langsung; jangan samakan jumlah gambar dengan jumlah motif. |
| 10_hog_failures.py - agregasi CSV | 08a-d, CSV hog_*, ranking HOG sigma 0 dan 3. Bentuk pasangan terarah kelas query ke kelas Top-1 salah, distribusi margin bersih menurut outcome, min jarak relevan/nonrelevan per query-kondisi, serta perubahan masing-masing relatif ke clean. | fig10_hog dan tabel komponen jarak; margin=min_nonrel-min_rel sama dengan query CSV; 43 kegagalan pada sigma 3, total pasangan berarah harus cocok, pertahankan semua 236 untuk distribusi margin dan laporkan denominator tiap kuartil. |

## Kekosongan dan urutan kerja

Perbandingan gabungan memuat nilai kosong untuk unique_top1 dan ringkasan absolute shift HOG/Global; hitung dari query/ranking, jangan isi nol. Ranking lengkap cukup untuk Top-5, kedua arah pergeseran, Kendall dan komponen margin. Belum ada CSV khusus Kendall, pasangan jarak antarquery, histogram mentah, profil intensitas, peta fitur atau CI FTR. Cache fitur evaluator hanya di memori. Pemilihan kasus gagal bersifat ilustratif; sertakan aturan dan frekuensi populasi agar panel tidak dianggap estimasi.

Prioritas: (1) kunci manifest, split dan sumber CSV aktif; (2) kerjakan 01, 02, 05 dan 06; (3) turunkan 07, 09, 10 dari ranking; (4) validasi preprocessing piksel, lalu 03, 04, 08; (5) bila diperlukan hitung CI FTR. Simpan tabel sumber plot, versi perangkat lunak dan konfigurasi seleksi bersama keluaran baru sebelum penyusunan paper.

Verifikasi tabel figure 05: seluruh 12 kombinasi P@1, mAP@5 dan FTR cocok dengan agregasi query; 24 point estimate bootstrap cocok dan berada dalam batas interval tersimpan. Audit membaca CI yang tersedia tanpa menjalankan ulang resampling. Pemeriksaan CSV memakai Python Anaconda base karena Windows memblokir modul pandas di environment pcd-batik saat audit.
