# Time Series Analysis & Forecasting: Pharmacy Sales

Forecasting monthly pharmacy sales for the next six months (Oct 2019 – Mar 2020) to support inventory,
staffing and planning. Course assignment: G41-AIML, Time Series Analysis & Forecasting.

## 1. Problem statement
A retail pharmacy wants to predict future sales to manage inventory, staffing and business planning, but struggles
with seasonal patterns and fluctuations. This project analyses historical sales, identifies trend, seasonality and
stationarity, builds and compares forecasting models, and predicts sales for the next six months.

## 2. Dataset
- **Source:** Kaggle, *Pharma Sales Data* (milanzdravkovic): https://www.kaggle.com/datasets/milanzdravkovic/pharma-sales-data
- Point-of-sale data from one pharmacy, built from about 600,000 transactions (2014–2019). A selected group of 57 drugs is
  classified into 8 ATC categories and resampled to hourly, daily, weekly and monthly files.
- Files used: `salesmonthly.csv` (70 rows), `salesdaily.csv` (2,106 rows), `saleshourly.csv` (50,532 rows).
  The forecasting target is the **monthly total of the 8 groups**.
- Cleaned dataset: `Dataset/pharma_monthly_clean.csv`.

| Code | Plain-English name | Typical examples |
|---|---|---|
| M01AB | Diclofenac-type anti-inflammatories | diclofenac |
| M01AE | Ibuprofen-type anti-inflammatories | ibuprofen, naproxen |
| N02BA | Aspirin-type painkillers | aspirin |
| N02BE | Paracetamol-type painkillers | paracetamol |
| N05B | Anti-anxiety medicines | hydroxyzine, diazepam |
| N05C | Sleeping pills and sedatives | zolpidem |
| R03 | Asthma and COPD medicines | salbutamol |
| R06 | Allergy medicines | cetirizine, loratadine |

(Examples are typical members of each class; the dataset lists only the codes.)

## 3. Methodology
1. **Preprocessing:** parsed dates, sorted chronologically, removed duplicate dates, set month-end frequency, summed the
   8 groups. Dropped the partial last month (Oct 2019, data ends on Oct 8). Jan 2017 had near-zero sales in all groups
   (a data gap) and was linearly interpolated. Final series: **69 months (Jan 2014 – Sep 2019)**.
2. **EDA:** historical plot, 3- and 12-month rolling averages, seasonal plot, category analysis, outlier check (flagged,
   not removed: Oct 2014 and Jan 2019 are genuine seasonal peaks).
3. **Decomposition:** additive, period 12, on training data. Seasonal strength 0.72, trend strength 0.43.
4. **Stationarity (ADF, training data):** original series p = 0.0017 (stationary); first difference p < 0.001; seasonal
   difference p = 0.0091. No differencing needed for ARIMA (d = 0).
5. **Split (chronological, no shuffling):** train Jan 2014 – Mar 2019 (63 months); test Apr – Sep 2019 (6 months).
6. **Models** (all tuned on training data only): Naive; Moving Average (k = 12, chosen on a validation window inside the
   training period); ARIMA(2,0,2) by AIC; Holt-Winters (no trend, multiplicative seasonality, chosen by AICc);
   bonus SARIMA(0,0,2)x(1,1,1,12) by AIC.
7. **Evaluation:** MAE, RMSE, MAPE on the same six-month test window from the same cutoff; best model selected mainly by RMSE.
8. **Future forecast:** best model refit on all 69 months and used to forecast the next six months.

## 4. Results

| Model | MAE | RMSE | MAPE (%) |
|---|---:|---:|---:|
| Naive Forecasting | 402.0 | 442.6 | 26.20 |
| Moving Average (k=12) | 328.0 | 376.7 | 21.62 |
| **ARIMA(2,0,2)** | **110.4** | **128.3** | **6.78** |
| Holt-Winters | 140.2 | 165.4 | 9.09 |
| SARIMA (bonus) | 141.0 | 156.9 | 8.40 |
| Seasonal Naive (extra reference) | 131.6 | 146.3 | 8.17 |

**Best model: ARIMA(2,0,2)**, lowest on RMSE, MAE and MAPE. Caveat: rolling-origin validation inside the training data
(6 windows that include October peaks) ranked Holt-Winters first (mean RMSE 309.1), then ARIMA (344.5) and SARIMA (384.1).
The test window contains only 6 low-season months, so ARIMA, SARIMA and Holt-Winters cannot be separated with confidence.

**Bonus (SARIMA with prediction intervals):** all 6 actual test values fell inside the 95% interval. A 95% prediction
interval is the range in which a future value is expected to fall about 95% of the time if the model assumptions hold; it
includes the random noise of an individual month and widens with the horizon. The intervals here are wide (about ±500 units).

### Six-month forecast (units)

| Month | ARIMA | ARIMA 95% | SARIMA | SARIMA 95% |
|---|---:|---|---:|---|
| Oct 2019 | 1,864 | 1,273 – 2,456 | 2,500 | 2,013 – 2,987 |
| Nov 2019 | 2,039 | 1,446 – 2,632 | 1,898 | 1,364 – 2,432 |
| Dec 2019 | 2,168 | 1,573 – 2,764 | 2,172 | 1,603 – 2,741 |
| Jan 2020 | 2,219 | 1,621 – 2,816 | 1,987 | 1,423 – 2,551 |
| Feb 2020 | 2,178 | 1,580 – 2,776 | 1,829 | 1,264 – 2,393 |
| Mar 2020 | 2,057 | 1,459 – 2,655 | 1,871 | 1,307 – 2,435 |

ARIMA forecasts 12,526 units in total, 6.5% below the same months a year earlier (SARIMA: 8.5% below). Part of the gap is a
high base: Jan 2019 was an unusual spike (2,908 units). Plain ARIMA has no seasonal term, so it does not reproduce the
October peak; SARIMA does.

## 5. Key findings
- **Strong seasonality:** October is about +741 units above an average month, December +347, January +235; July is −412 and June and August about −325.
- **Weak trend:** the 12-month average rose to about 2,100 (2016), fell to about 1,500 (early 2018) and recovered to about 1,950. Last 12 months were +4.7% vs the previous 12.
- **Paracetamol-type painkillers (N02BE) are about 49% of all sales.** Fastest growth: asthma/COPD medicines (+29.5%) and sleeping pills (+28.9%, small base); aspirin-type painkillers fell 5.0%.
- **Busiest times** (hourly data): Saturday is the busiest day (about 8% above the average day), Thursday the quietest; busiest hours 11:00, 19:00 and 20:00; weekend evenings go quiet earlier.

## 6. Answers to the assignment questions
1. **Time series vs traditional data:** observations are ordered in time and depend on earlier values (autocorrelation); they have trend and seasonality and need chronological splits.
2. **Seasonality / trend:** strong yearly seasonality (strength 0.72); no steady upward trend (strength 0.43).
3. **Stationary?** Yes by ADF (p = 0.0017, statistic below the 1% critical value). ADF does not test seasonality, and only 59 observations were available.
4. **Why not shuffle?** It breaks time order and leaks future information into training.
5. **Best model:** ARIMA(2,0,2) on the test window (RMSE 128.3), with the caveats in Section 4.
6. **Good on history, poor on the future?** Yes. ARIMA scored RMSE 128 on the test window but averaged 345 across rolling-validation windows that included peaks.
7. **Business use:** see Section 7.

## 7. Business recommendations
- Stock up before October and keep December–January stock elevated; plan lean in June–August (reduce orders, schedule leave).
- The models disagree on October 2019 (ARIMA about 1,864, SARIMA about 2,500). For critical medicines plan for the higher case or hold safety stock.
- Protect availability of paracetamol-type painkillers first (about half of all sales).
- Staff for Saturdays and for the 11:00 and 19:00–20:00 peaks; review weekend closing hours.
- Refit the models monthly and track forecast against actual sales.

## 8. Limitations
- 69 months from a single pharmacy; quantity sold, not revenue; no external drivers (outbreaks, promotions, prices, stock-outs).
- The test set is only 6 low-season months, so the model ranking is not conclusive.
- Prediction intervals assume normal errors and a stable pattern, and are wide.
- The dataset description says the data was pre-processed, yet Jan 2017 still showed a recording gap, which we imputed. Forecasts of a single month are uncertain; treat them as guidance.

## 9. Interactive dashboard
A Streamlit dashboard (`app.py`) presents the EDA, forecasts, model comparison and busiest times, with filters for years
and medicine groups.
```bash
pip install -r requirements.txt
streamlit run app.py
```
![Overview](outputs/dashboard/01_overview.png)
![Medicine groups](outputs/dashboard/02_medicine_groups.png)
![Busiest times](outputs/dashboard/03_busiest_times.png)
![Model lab](outputs/dashboard/04_model_lab.png)

## 10. Project structure
TimeSeries-Forecasting/
├── app.py Streamlit dashboard
├── README.md
├── requirements.txt
├── Dataset/
│ ├── Pharma sales data/ original CSVs from Kaggle
│ └── pharma_monthly_clean.csv
├── notebooks/01_pharma_forecasting.ipynb (+ .html copy)
└── outputs/
├── figures/ plots 01–09
├── dashboard/ dashboard screenshots
├── model_comparison.csv, model_comparison_required.csv
├── future_forecast_6_months.csv, test_forecasts.csv


## 11. Reproduce
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab        # open notebooks/01_pharma_forecasting.ipynb, Restart and Run All
streamlit run app.py
```