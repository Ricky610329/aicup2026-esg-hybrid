**English** | [繁體中文](README.zh-TW.md)

# datasets/ — official competition data (download it yourself)

The official **AI CUP 2026 ESG 永續承諾驗證競賽** data is **not bundled** with this
repository. Download the three files from the competition platform and place them here,
**exactly** as below, before running any reproduce step:

```
datasets/
├── vpesg4ktrain1000v1.json        # labeled train   (id 10001–11000)
├── vpesg4k_val_1000.json          # official val     (id 11001–12000)
└── test/
    └── vpesg4k_test_2000.json     # unlabeled test   (id 12001–14000)
```

Who needs what:

| File | Used by |
|---|---|
| `test/vpesg4k_test_2000.json` | `integration/build_v5o.py`, `integration/make_submission.py` |
| `vpesg4k_val_1000.json` | `integration/evaluate_val.py` (validation ground truth) |
| `vpesg4ktrain1000v1.json` | encoder fine-tuning (Route B) |

Filenames must match exactly. Nothing else needs to change.
