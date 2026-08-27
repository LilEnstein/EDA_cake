# EDA Cake - Credit Risk

Phan tich du lieu credit risk cho tap `cake_labelled_features`.

## Cau truc

```
data/
  cake_labelled_features.csv          # input (403 x 377, target = Y)
notebooks/
  01_data_reconnaissance.ipynb        # Phase 1 - data reconnaissance
reports/eda/
  01_data_profile.csv                 # profile thong ke tung feature
  01_data_quality.csv                 # co chat luong + tin hieu leakage + drift
  01_feature_inventory.csv            # semantic type, role, suggested_action
  01_eda_warnings.csv                 # canh bao cho cac phase sau
  01_eda_watchlist.csv                # feature can review truoc khi modeling
  01_slice_target.csv                 # bad rate theo `dataset`
  01_slice_psi.csv                    # PSI giua cac lat cat `dataset`
  01_vintage_bad_rate.csv             # bad rate theo thang (moi cot datetime)
  01_run_summary.json                 # config + version + so lieu tong hop cua lan chay
  figures/                            # 6 bieu do PNG
```

## Chay lai

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_reconnaissance.ipynb
```

Notebook tu tim project root, chay duoc tu bat ky thu muc nao. Seed co dinh
(`RANDOM_SEED = 42`), khong co buoc nao phu thuoc thu tu ngau nhien - chay lai
cho ket qua giong het.

## Notebook 01 - Data Reconnaissance

Chi **quan sat va mo ta**: khong feature selection, khong modeling, khong sua
doi dataset (co assert kiem tra read-only o cuoi notebook).

Moi phan loai deu duoc *infer* tu du lieu. Cac nguong va regex pattern nam trong
mot dataclass `ReconConfig` duy nhat - khong hard-code ten feature o bat ky dau.

### Ket qua chinh

| Hang muc | Gia tri |
|---|---|
| Shape | 403 rows x 377 columns (1.54 MB deep) |
| Target | `Y`, nhi phan, 0 missing |
| Bad rate | 34.74% (140 bad / 263 good) |
| Leakage `high` | 2 (`hit_fpd5`, `fpd5_status` - xac dinh `Y` gan nhu hoan hao) |
| Unusable | 30 (16 all-missing + 14 constant) |
| Schema drift | 217 feature lech missing rate > 20pp giua hai lat cat |
| Distribution drift | 38 feature co PSI >= 0.25 |
| Watchlist | 62 feature can review truoc khi modeling |

### Canh bao quan trong nhat

1. **Leakage**: `hit_fpd5` / `fpd5_status` la ket qua sau giai ngan, khong the
   dung lam feature.
2. **Hai lat cat khong dong nhat**: bad rate 42.22% (`set1`, thang 6) so voi
   19.55% (`set2`, thang 7); hon mot nua so cot chi ton tai o mot lat cat.
3. **p >> n**: 377 feature tren 403 quan sat - moi ket qua univariate deu co
   variance rat cao.
