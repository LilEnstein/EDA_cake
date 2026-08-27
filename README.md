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
  01_unusable_proof.csv               # bang chung tho cho tung cot "vo dung"
  01_discrete_features.csv            # khao sat rieng 195 bien roi rac (195 x 47)
  01_type_numeric.csv                 # 136 bien lien tuc: skew, kurtosis, outlier IQR, PSI
  01_type_categorical.csv             # 9 bien categorical: nhan, Cramer's V, loi ma hoa
  01_type_datetime.csv                # 5 cot thoi gian: pham vi, lo hong, ngay tuong lai
  01_type_json.csv                    # 2 cot JSON: muc cot
  01_type_json_keys.csv               # 26 khoa flatten tu JSON: muc tung khoa
  01_type_empty_constant.csv          # 30 cot chet: support theo tung lat cat
  01_slice_schema_matrix.csv          # do phu du lieu tung cot theo tung lat cat
  01_recon_summary.html               # trang tong ket truc quan (self-contained)
  01_slice_target.csv                 # bad rate theo `dataset`
  01_slice_psi.csv                    # PSI giua cac lat cat `dataset`
  01_vintage_bad_rate.csv             # bad rate theo thang (moi cot datetime)
  01_run_summary.json                 # config + version + so lieu tong hop cua lan chay
  figures/                            # 18 bieu do PNG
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
| Target khong dong nhat | `Y` o hai lat cat den tu hai nguon khac nhau |
| Schema khong tuong thich | 221 cot chi ton tai o mot lat cat |
| Distribution drift | 38/105 cot do duoc PSI co PSI >= 0.25 |
| Watchlist | 62 feature can review truoc khi modeling |
| Bien roi rac | 195 (52% so cot); 75 nhi phan; PSI chi do duoc 60 |
| Bien lien tuc | 136; 46 bien co abs(skew) > 3; PSI chi do duoc 71 |
| Loi ma hoa categorical | 3 (ma hoa trung lap, nhan thay the missing, nhan gop 93.7%) |
| Khoa JSON chua dung | 26 (sau toi 3 cap, 5 khoa phu >= 90%) |

### Canh bao quan trong nhat

1. **Target khong cung mot dinh nghia**: o `set1` (thang 6), `Y` bang dung
   `hit_fpd5` - khop 100%, 270/270 dong. O `set2` (thang 7), `hit_fpd5`,
   `fpd5_status` va `is_matured` deu thieu TOAN BO nhung ca 133 dong van co nhan.
   Nhan hai lat cat sinh ra tu hai nguon khac nhau -> bad rate tong hop 34.74%
   va chenh lech 22.67pp deu khong dien giai duoc cho den khi data owner xac nhan.
2. **Schema khong tuong thich**: `set1` co du lieu o 359/377 cot, `set2` chi 140.
   221 cot chi ton tai o mot lat cat (ke ca `age`, `gender`, `disbursed_amount`).
   Hai lat cat con chong lan 2 ngay (29-30/06) nen khong phai mot phep cat
   thoi gian sach.
3. **Diem mu khi do drift**: chi tinh duoc PSI cho 105/330 cot numeric. Voi 225
   cot con lai, "khong co canh bao drift" nghia la "khong do duoc", khong phai
   "on dinh".
4. **p >> n**: 377 feature tren 403 quan sat (140 bad) - moi ket qua univariate
   deu co variance rat cao.
