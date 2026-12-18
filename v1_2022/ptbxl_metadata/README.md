# PTB-XL metadata, redistributed

The two CSV files the 2022 notebooks actually read, kept here so the labelling step can be
reproduced without a PhysioNet download.

| file | what it is |
|---|---|
| `ptbxl_database.csv` | One row per record: `ecg_id`, `patient_id`, `scp_codes`, `strat_fold`, filenames. Record selection and labelling read the `scp_codes` column. |
| `scp_statements.csv` | The SCP-ECG statement dictionary, which maps each code to its diagnostic class. |
| `LICENSE.txt` | PhysioNet's licence for the dataset, CC BY 4.0. |

Not included, because the notebooks do not need them and they are large: `RECORDS`,
`SHA256SUMS.txt`, and the waveform files themselves. Get those from
https://physionet.org/content/ptb-xl/1.0.1/

Source: Wagner et al., "PTB-XL, a large publicly available electrocardiography dataset",
Scientific Data 7, 154 (2020). PhysioNet. CC BY 4.0.
