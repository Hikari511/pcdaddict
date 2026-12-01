# 09D.2 - Validasi scientific figures

## Data dan pemilihan

Figure 01 memakai JPG asli dari manifest_sources_v01. Dari kelas aktif terurut, pilih delapan indeks merata (linspace, pembulatan terdekat), gunakan source_id terkecil. Panel b mencakup empat sumber kelas terpilih pertama. Sampel sistematis ini ilustratif. Nama dan ID: 1 Sekar Kemuning 1, 9 Sekar Gudhe 1, 18 Sekar Dhuku 1, 26 Sekar Nangka 1, 34 Kuncup Kanthil 1, 42 Gedhangan 1, 52 Sekar Blimbing 1, 60 Sekar Gambir 1, 1 Sekar Kemuning 1, 1 Sekar Kemuning 2, 1 Sekar Kemuning 3, 1 Sekar Kemuning 4. Seluruh 240 SHA-256 cocok; panel b memiliki empat hash berbeda.

Figure 02 mengikuti manifest, query_gallery_splits_v01, evaluator 04c/05b/07b serta modul fitur. Hitungan dan parameter diagram ada di fig02_protocol.json. Terverifikasi 960 JPG, 720 rotasi, 240 sumber, 237 hash unik; empat sumber kelas 48 berhash sama. Empat putaran masing-masing memuat 59 query dan 177 gallery. Setiap descriptor dibandingkan hanya dengan descriptor sejenis.

Figure 06 memakai blur_ranking_v01 dan blur_query_v01 aktif serta split dan manifest. Pilih kandidat pertama menurut (round, query_path) secara leksikografis. Daftar berikut menyajikan gallery berurutan dari rank 1 sampai 5; CSV pendamping menyimpan presisi penuh.

## Kasus retrieval

### Panel a - 10 Sekar Ketongkeng 1, putaran 1

HOG: correct Top-1 at every sigma; at least one relevant image changes rank from 0 to 3. Kandidat: 141.

- Sigma 0: 10 Sekar Ketongkeng 3, 10 Sekar Ketongkeng 2, 10 Sekar Ketongkeng 4, 46 Sekar Lintang 4, 46 Sekar Lintang 2
- Sigma 1: 10 Sekar Ketongkeng 3, 10 Sekar Ketongkeng 2, 10 Sekar Ketongkeng 4, 46 Sekar Lintang 4, 46 Sekar Lintang 2
- Sigma 2: 10 Sekar Ketongkeng 3, 10 Sekar Ketongkeng 2, 10 Sekar Ketongkeng 4, 30 Sekar Dlima 3, 35 Sekar Dangan 2
- Sigma 3: 10 Sekar Ketongkeng 2, 10 Sekar Ketongkeng 3, 10 Sekar Ketongkeng 4, 30 Sekar Dlima 3, 30 Sekar Dlima 4

### Panel b - 1 Sekar Kemuning 1, putaran 1

HOG: correct Top-1 at sigma 0 and incorrect at sigma 3. Kandidat: 43.

- Sigma 0: 1 Sekar Kemuning 2, 1 Sekar Kemuning 3, 1 Sekar Kemuning 4, 23 Sekar Keben 2, 11 Brendhi 2
- Sigma 1: 1 Sekar Kemuning 2, 1 Sekar Kemuning 3, 1 Sekar Kemuning 4, 23 Sekar Keben 2, 11 Brendhi 2
- Sigma 2: 1 Sekar Kemuning 2, 23 Sekar Keben 2, 1 Sekar Kemuning 4, 1 Sekar Kemuning 3, 35 Sekar Dangan 4
- Sigma 3: 30 Sekar Dlima 4, 30 Sekar Dlima 3, 35 Sekar Dangan 4, 30 Sekar Dlima 2, 35 Sekar Dangan 2

### Panel c - 1 Sekar Kemuning 1, putaran 1

Global LBP: non-Sari Mulat query; Top-1 is Sari Mulat at each of sigma 1, 2 and 3. Kandidat: 225.

- Sigma 0: 49 Sekar Mindi 4, 1 Sekar Kemuning 2, 16 Sekar Randhu 4, 1 Sekar Kemuning 4, 47 Sekar Kenanga 3
- Sigma 1: 54 Sari Mulat 4, 54 Sari Mulat 3, 50 Tanjung Gunung 3, 50 Tanjung Gunung 4, 54 Sari Mulat 2
- Sigma 2: 54 Sari Mulat 4, 54 Sari Mulat 3, 50 Tanjung Gunung 3, 50 Tanjung Gunung 4, 54 Sari Mulat 2
- Sigma 3: 54 Sari Mulat 4, 54 Sari Mulat 3, 50 Tanjung Gunung 3, 50 Tanjung Gunung 4, 54 Sari Mulat 2

## Validasi dan keterbatasan

12 ranking lengkap terpilih memiliki 177 path gallery sah per putaran, peringkat berurutan dan jarak monoton. Top-1 cocok dengan query CSV. Pada 60 gallery yang ditampilkan, relevansi cocok dengan ID kelas. Galat maksimum cosine distance dibanding ekstraksi ulang: 7.11e-15 (toleransi 1e-10). Vektor dari piksel tampilan cocok dengan extract_features pada toleransi absolut 1e-12. Gallery memakai sigma 0. Label REL/NON dapat dibaca tanpa warna. Kasus dipilih bersyarat; prevalensi populasi tidak diestimasi dari panel.

## Lingkungan dan keluaran

Pembuatan 01/02/06, validasi dan pengarsipan: Python 3.14.6 / Windows AMD64; OpenCV 5.0.0; numpy 2.4.6, pandas 3.0.3, scipy 1.18.0, scikit-image 0.26.0, matplotlib 3.11.0, Pillow 12.3.0. Tahap 09D sebelumnya menggunakan Anaconda base. Untuk 01-09B historis, versi runtime per eksekusi tidak tercatat secara lengkap; environment saat ini tidak membuktikan versi historis.

Setiap PNG baru diekspor dan dibuka untuk validasi pada 300 DPI. PDF untuk semua panel; SVG tambahan untuk diagram. Rincian sumber data, hash pilihan, parameter dan jarak berada di file CSV/JSON pendamping.

- results/figures/paper/fig01_dataset.pdf
- results/figures/paper/fig01_dataset.png
- results/figures/paper/fig01_samples.csv
- results/figures/paper/fig02_framework.pdf
- results/figures/paper/fig02_framework.png
- results/figures/paper/fig02_framework.svg
- results/figures/paper/fig02_protocol.json
- results/figures/paper/fig06_rank_evidence.csv
- results/figures/paper/fig06_selection.json
- results/figures/paper/fig06a_top5.pdf
- results/figures/paper/fig06a_top5.png
- results/figures/paper/fig06b_top5.pdf
- results/figures/paper/fig06b_top5.png
- results/figures/paper/fig06c_top5.pdf
- results/figures/paper/fig06c_top5.png

## Isi arsip

PCD_Batik_Nitik_Paper_Evidence_v01.zip; ukuran tepat dalam byte: 000034137516. 67 file. Struktur relatif:

- data/processed/manifest_sources_v01.csv
- data/processed/query_gallery_splits_v01.csv
- docs/09D2_figure_generation_report.md
- docs/09D_figure_readiness_audit.md
- docs/preprocessing_pipeline.md
- README-09D2.md
- requirements-09D2.txt
- results/baseline_clean_query_v01.csv
- results/baseline_clean_ranking_v01.csv
- results/blur_query_v01.csv
- results/blur_ranking_v01.csv
- results/blur_summary_v01.csv
- results/blur_transitions_v01.csv
- results/class_bootstrap_ci_v01.csv
- results/comparison_three_descriptors_v01.csv
- results/figures/comparison_ftr.png
- results/figures/comparison_map_at_5.png
- results/figures/comparison_p_at_1.png
- results/figures/hog_confusion_examples_sigma3.png
- results/figures/paper/fig01_dataset.pdf
- results/figures/paper/fig01_dataset.png
- results/figures/paper/fig01_samples.csv
- results/figures/paper/fig02_framework.pdf
- results/figures/paper/fig02_framework.png
- results/figures/paper/fig02_framework.svg
- results/figures/paper/fig02_protocol.json
- results/figures/paper/fig06_rank_evidence.csv
- results/figures/paper/fig06_selection.json
- results/figures/paper/fig06a_top5.pdf
- results/figures/paper/fig06a_top5.png
- results/figures/paper/fig06b_top5.pdf
- results/figures/paper/fig06b_top5.png
- results/figures/paper/fig06c_top5.pdf
- results/figures/paper/fig06c_top5.png
- results/hog_class_failure_v01.csv
- results/hog_confusion_pairs_v01.csv
- results/hog_failed_queries_sigma3_v01.csv
- results/hog_failure_analysis_v01.csv
- results/hog_margin_quartiles_v01.csv
- results/lbp_spatial_query_v01.csv
- results/lbp_spatial_ranking_v01.csv
- results/lbp_spatial_summary_v01.csv
- results/lbp_spatial_transitions_v01.csv
- src/01_inspect_image.py
- src/02_audit_dataset.py
- src/03_validate_query_gallery.py
- src/04_baseline_cbir.py
- src/04c_evaluate_clean_baseline.py
- src/04d_inspect_clean_results.py
- src/05b_evaluate_blur_all.py
- src/06a_analyze_rank_shift.py
- src/06b_audit_blur_ranking.py
- src/06c_check_pilot_consistency.py
- src/06d_inspect_lbp_histogram.py
- src/06e_check_lbp_collapse.py
- src/07a_test_lbp_spatial.py
- src/07b_evaluate_lbp_spatial.py
- src/07c_audit_spatial_top1.py
- src/08a_analyze_hog_failures.py
- src/08b_analyze_hog_margin.py
- src/08c_analyze_hog_confusion.py
- src/08d_visualize_hog_failures.py
- src/09a_prepare_results_figures.py
- src/09b_class_bootstrap.py
- src/image_features.py
- src/lbp_spatial_features.py
- src/paper/09d2_generate.py
