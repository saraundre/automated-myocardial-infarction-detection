# Data in this repository

Three groups of files here are not this project's own work. They are derived from, or copied
verbatim out of, two PhysioNet datasets. Both are released under CC BY 4.0, which permits
redistribution and Adapted Material with attribution. This file is that attribution.

## 1. `v1_2022/committed_arrays/`

The four `.npy` files the 2022 pipeline produced and committed: extracted beat features, 36 floats
per beat, and their labels. Not ECG signal. They are here so the leakage proof runs without
downloading anything.

No identifiers of any kind are present, and that is measured rather than argued. The two `X`
arrays are `float64` of shape (n, 36, 1) and the two `y` arrays are `int32` class labels. There is
no `ecg_id`, no `patient_id`, no filename, no demographic field and no free text. Adapted Material
of PTB-XL.

## 2. `v1_2022/ptbxl_metadata/`

`ptbxl_database.csv` and `scp_statements.csv`, copied byte for byte out of PTB-XL v1.0.1, together
with that release's `LICENSE.txt`. These are not adapted, they are redistributed.

`ptbxl_database.csv` therefore carries what PhysioNet published: one row for each of 21,837
recordings from 18,885 patients, with a pseudonymous `patient_id`, age, sex, height, weight,
recording date, nurse and site codes, and free text German diagnostic reports. The
pseudonymisation is the dataset authors' and the licence permits the redistribution.

## 3. `v2_2026/features.npz`

Adapted Material of both PTB-XL and PTB-XL+. It holds `ecg_id`, `patient_id`, `strat_fold`,
`label`, and three 14,787 by 36 feature matrices, one per reference extractor. The two identifier
columns are PTB-XL's own pseudonymous ones and are kept deliberately: patient-disjoint folds
cannot be built without knowing which rows share a patient, which is the whole point of the clean
arm.

## Cite

PTB-XL, for groups 1, 2 and 3:

> Wagner, P., Strodthoff, N., Bousseljot, R., Samek, W., & Schaeffter, T. (2020).
> PTB-XL, a large publicly available electrocardiography dataset (version 1.0.1). PhysioNet.
> RRID:SCR_007345. https://doi.org/10.13026/x4td-x982
>
> Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F.I., Samek, W., Schaeffter, T.
> (2020). PTB-XL: A Large Publicly Available ECG Dataset. Scientific Data 7, 154.

PTB-XL+, for group 3:

> Strodthoff, N., Mehari, T., Nagel, C., Aston, P., Sundar, A., Graff, C., Kanters, J.,
> Haverkamp, W., Doessel, O., Loewe, A., Bar, M., & Schaeffter, T. (2023). PTB-XL+, a
> comprehensive electrocardiographic feature dataset (version 1.0.1). PhysioNet.
> RRID:SCR_007345. https://doi.org/10.13026/g6h6-7g88
>
> Strodthoff, N., Mehari, T., Nagel, C. et al. (2023). PTB-XL+, a comprehensive
> electrocardiographic feature dataset. Scientific Data 10, 279.
> https://doi.org/10.1038/s41597-023-02153-8

Both are listed by PhysioNet as Database Open Access, not credentialed, with no data use
agreement, under the Creative Commons Attribution 4.0 International Public License, whose full
text is at https://creativecommons.org/licenses/by/4.0/legalcode and whose summary is at
https://creativecommons.org/licenses/by/4.0/. PTB-XL's copy of that text is in
`v1_2022/ptbxl_metadata/LICENSE.txt`.

One gap, stated rather than papered over. The PTB-XL+ download kept here is four CSV files without
the release's own `LICENSE.txt` or `SHA256SUMS.txt`, so which of the two releases it came from is
not recorded locally. PhysioNet's release note for 1.0.1 reads "Extended author list and dataset
description", and neither release page says the feature files changed, so the citation above names
1.0.1. Anyone who needs certainty should hash the CSVs against `SHA256SUMS.txt` in each release.
PTB-XL+ also omits automatic diagnosis statements from Uni-G, which PhysioNet attributes to usage
restrictions; nothing here depends on them.

## Licence of this repository's own code and prose

MIT, see [LICENSE](LICENSE). Everything described above is excluded from it and stays under
CC BY 4.0 as PTB-XL and PTB-XL+ material.

## Two precisions on the mechanism

The write-ups say the committed arrays cannot be traced back to a recording because `np.delete`
removed the identifier column. The conclusion is right and the mechanism is slightly off, so both
are set straight here rather than left to a reader to catch.

`patient_id` was never at risk in 2022. The pipeline read the whole metadata CSV into a dataframe,
so the column sat in memory, but feature extraction selected only `ecg_id` and `filename_hr`, and
`patient_id` never reached an array.

`np.delete` did not by itself remove record identity. It dropped the interpolated `ecg_id` column,
and `filename_hr` survived it. That path embeds the zero-padded `ecg_id`: checked here against
`v1_2022/ptbxl_metadata/ptbxl_database.csv`, it does so in all 21,837 rows, with no exceptions.
Record identity survived the delete and was lost only at the later step that saved the numeric
feature arrays. That is still why the residual beat-level and patient-level leakage cannot be
measured from those arrays: by the time they were written, nothing linked a row to a recording.
