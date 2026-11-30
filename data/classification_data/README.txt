DATA PLACEMENT -- data/classification_data/
============================================

The SIC data is derived from CompanyWeb and is not redistributed in this
repository; parquet files are excluded by the *.parquet rule in .gitignore.
To run the pipeline, obtain the data from its original sources and place it
here with these exact names:

data/classification_data/
|-- splits/
|   |-- train/train_dataset.parquet      (SIC train split; input of script 5)
|   |-- val/val_dataset.parquet          (SIC validation split; input of script 5)
|   |-- test/test_dataset.parquet        (SIC test split; input of script 5)
|   `-- common_labels/                   [shipped] label_count_dict_*.json: class counts per split
|-- train_CPC_dataset_commons.parquet    (CPC patent texts; used by script 2, condition full)
|-- classes_details_with_metrics_top3.json  [shipped] per-class results, mean over seeds 42-44
`-- testing_stats_perclass.json          [shipped] baseline per-class test F1, mean over seeds 42-44

Script 5 writes the cleaned splits to splits_clean/ and the cleaned training
set to train_dataset.parquet, which is the input of scripts 1-4.

Required columns
  train/val/test_dataset.parquet     : cid, text, sic4, n_pages, sic_label, sic_code, word_count
  train_CPC_dataset_commons.parquet  : cpc_code, text
