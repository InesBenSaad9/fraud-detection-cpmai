# Data

The notebook expects a file named `fraud_dataset_interpretable.csv` in its working
directory (in Colab: upload it to the session files).

**The dataset is synthetic.** It was generated according to the host company's
standards, because no real banking data was available. See the main README for what
this does and does not allow you to conclude.

## Schema (50,000 rows, 11 columns)

| Column | Description |
|---|---|
| `amount` | Transaction amount |
| `hour_of_day` | Hour of the transaction (0-23) |
| `day_of_week` | Day of the week (0-6) |
| `merchant_category` | Merchant category (9 categories) |
| `distance_from_home_km` | Distance from the customer's usual location |
| `is_foreign_transaction` | Foreign transaction (0/1) |
| `num_transactions_last_hour` | Number of transactions in the last hour |
| `account_age_days` | Account age in days |
| `card_present` | Card physically present (0/1) |
| `is_new_merchant` | First purchase at this merchant (0/1) |
| `class` | Target: 0 = normal, 1 = fraud (850 frauds, 1.7%) |
