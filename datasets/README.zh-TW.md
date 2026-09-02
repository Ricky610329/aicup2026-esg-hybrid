[English](README.md) | **繁體中文**

# datasets/ — 官方競賽資料（請自行下載）

主辦方的官方 **AI CUP 2026 ESG 永續承諾驗證競賽** 資料**未隨本 repo 附帶**。請自競賽平台下載以下
三個檔案，並**完全照下方結構**放入 `datasets/`，再執行任何重現步驟：

```
datasets/
├── vpesg4ktrain1000v1.json        # 標註訓練集   (id 10001–11000)
├── vpesg4k_val_1000.json          # 官方驗證集   (id 11001–12000)
└── test/
    └── vpesg4k_test_2000.json     # 未標註測試集 (id 12001–14000)
```

誰需要哪個檔案：

| 檔案 | 使用者 |
|---|---|
| `test/vpesg4k_test_2000.json` | `integration/build_v5o.py`、`integration/make_submission.py` |
| `vpesg4k_val_1000.json` | `integration/evaluate_val.py`（驗證集標準答案） |
| `vpesg4ktrain1000v1.json` | 編碼器微調（Route B） |

檔名必須完全相同，其餘不需更動。
