DATA PLACEMENT -- data/classification_data/
============================================

The SIC classification data is derived from CompanyWeb and is NOT redistributed
in this repository. The parquet files also exceed GitHub's 100 MB limit, so they
are excluded from git via the `*.parquet` rule in .gitignore and will NOT be
pushed. To run the pipeline, obtain the data from its original source and
recreate the structure below with these EXACT names:

data/classification_data/
|-- train_dataset.parquet                (SIC training set; used by scripts 2, 3, 4)
|-- train_CPC_dataset_commons.parquet    (CPC patent texts; public source; used by script 2)
|-- testing_stats_perclass.json          [shipped] baseline per-class F1; used by script 1
`-- splits/
    |-- train/train_dataset.parquet      (baseline train split; used by script 5)
    |-- val/val_dataset.parquet          (used by script 5)
    |-- test/test_dataset.parquet        (used by script 5)
    `-- common_labels/                   [shipped] label_count_dict_*.json (used by evaluation)

Required columns
  train/val/test_dataset.parquet     : cid, text, sic4, n_pages, sic_label, sic_code, word_count
  train_CPC_dataset_commons.parquet  : cpc_code, text

Note: the augmented training set is produced by script 4 (4_merge_to_train.py)
at outputs/4_train/train_dataset_enriched.parquet. Script 5 reads its augmented
input from splits/train/train_dataset_enriched_synthetic_v3_250.parquet --
copy script 4's output to that path (or adjust TRAIN_AUG_PATH in
5_remove_tiny_classes.py) before running script 5.
