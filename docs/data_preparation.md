## Data Preparation

Every image has one channel (`<case>_0000.nii.gz`) and a matching eight-field `<case>_info.npy` sidecar.

#### Example directory layout

```text
nnUNet_raw/
└── Dataset003/
    ├── dataset.json
    ├── imagesTr/
    │   ├── *_0000_0000.nii.gz
    │   ├── *_0001_info.npy
    │   ├── *_0000_0000.nii.gz
    │   ├── *_0001_info.npy
    │   └── ...
    ├── labelsTr/
    │   ├── *_0000.nii.gz
    │   ├── *_0001.nii.gz
    │   └── ...
    ├── imagesTs/
    │   ├── *_0002_0000.nii.gz
    │   ├── *_0002_info.npy
    │   └── ...
    ├── labelsTs/
    │   ├── *_0002.nii.gz
    │   └── ...
    ├── mr_imagesTs/
    │   ├── *_0003_0000.nii.gz
    │   ├── *_0003_info.npy
    │   └── ...
    └── mr_labelsTs/
        ├── *_0003.nii.gz
        └── ...
```

See [`dataset_reference.json`](../configs/dataset_reference.json) for the reference `dataset.plan`. The `imagesTr`/`labelsTr`folders are used for training and preprocessing.`imagesTs`and`mr_imagesTs` are independent inference inputs. Both CT and DWI volumes were registered to a standard CT brain template and underwent artifact removal before being converted to the nnU-Net v2 format. These preprocessing procedures are performed externally to this repository.

##### Example `dataset.json`

#### Metadata sidecar

For each `<case>_0000.nii.gz`, save `<case>_info.npy` alongside it. The file is a one-dimensional NumPy array with eight values in the order below:

| Index | Original clinical field    | Value expected by the trainer               |
| ----- | -------------------------- | ------------------------------------------- |
| `0` | Thrombectomy attempt count | Original numeric count                      |
| `1` | TICI grade                 | One of `1`, `2a`, `2b`, `2c`, `3` |
| `2` | Complete reperfusion       | `0` or `1`                              |
| `3` | Onset-to-imaging time      | Original numeric value                      |
| `4` | Onset-to-EVT time          | Original numeric value                      |
| `5` | Admission NIHSS            | Original NIHSS score                        |
| `6` | mRS                        | Original mRS score                          |
| `7` | Imaging modality           | `0` for CT, `1` for DWI                 |
