# Customer Churn Analysis & Retention Strategy
**Case Study: KKBox Subscription-Based Business**

## 📌 Project Overview
This project studies why subscribers of KKBox, a music streaming service, do not renew, and which of them a retention team should contact first. It uses the **KKBox Churn Prediction Challenge** data for memberships that expire in February and March 2017.

A user churns when no renewal follows within 30 days after the membership expires.

---

## 🔍 Key Findings

| Subscription status after the last transaction (March) | Users | Churn rate |
|---|---|---|
| Auto-renewal | 838,123 | 3.6% |
| Manual renewal | 101,311 | 35.7% |
| Cancelled, membership still running | 15,168 | 49.7% |
| No payment in 180 days | 16,358 | 81.3% |

- **Auto-renewal is the strongest signal.** Users who are not on auto-renewal are 13.7% of the base and 65% of all churners.
- **Most users without a recent payment are at the end of a plan of about a year.**
- **Payment methods differ mostly because of auto-renewal.** Method 38 has the highest churn among the large methods, and only 1.3% of its users are on auto-renewal.
- **Discounts affect few users.** Churn is high (36 to 37%) with an average discount of 50 to 200 NTD, but that is 0.2% of users.
- **A change in listening time is a weak signal.** In March, churn is 9.4% after a drop of more than half and 8.5% after an increase.

These are associations. They show whom to contact, not what will change their behaviour.

---

## 📈 Model Performance (March, not used for training)

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **Random Forest (selected)** | **0.841** | 0.553 | 61.3% | 52.8% | 0.57 |
| Logistic Regression | 0.824 | 0.527 | 55.4% | 53.9% | 0.55 |

| Who is contacted | Users | Share that churns | Churners reached |
|---|---|---|---|
| Model, top 5% | 48,548 | 72.5% | 40.3% |
| Model, top 10% | 97,096 | 53.3% | 59.2% |
| Everyone not on auto-renewal (no model) | 132,837 | 42.9% | 65.2% |
| Model, same number of users | 132,837 | 43.5% | 66.2% |

The model helps most when only a small group can be contacted. For large campaigns, the simple rule is almost as good.

### Correction to the first version
The first version reported a ROC-AUC of 0.916. Its features included transactions up to 31 March 2017, and those transactions decide the churn label. Features now stop before the expiry month. On the same features, this lowers the ROC-AUC from 0.937 to 0.821. Adding the subscription status brings it to 0.841.

---

## 🧪 Method
- **Labels:** `train.csv` (February expiries) and `train_v2.csv` (March expiries), together 1,082,190 different users.
- **Features:** transactions and listening logs from the 180 days before the first day of the expiry month.
- **Training:** February labels, with 20% of users held out to choose the model and threshold.
- **Test:** March labels.

---

## ⚠️ Limitations
- Only two expiry months are available, and churn rose from 6.4% to 9.0% between them.
- The subscription status was added after exploring both months, so the March score may be slightly optimistic.
- The data has no costs or revenue per user, so the best number of contacts cannot be calculated.
- Recommendations need a randomised test before a full rollout.

---

## 📂 Files
- `Customer Churn Analysis & Retention Strategy.ipynb` / `.html`: full analysis
- `Customer Churn Analysis & Action Plan.pdf`: summary and action plan
- `churn_features.py`: data loading and feature engineering

## ▶️ How to Run
1. Download the data from the [Kaggle competition](https://www.kaggle.com/c/kkbox-churn-prediction-challenge/data) and extract these files into `data_file/`: `train.csv`, `train_v2.csv`, `members_v3.csv`, `transactions.csv`, `transactions_v2.csv`, `user_logs.csv`, `user_logs_v2.csv`. They need about 35 GB. To use another folder, set the environment variable `KKBOX_DIR`.
2. Install the packages: `pip install duckdb pandas numpy scikit-learn matplotlib seaborn jupyter`
3. Run the notebook from top to bottom. The first run creates `kkbox.duckdb` (about 1.2 GB) in the data folder.

## 🛠 Tools & Technologies
Python (pandas, scikit-learn, Matplotlib, Seaborn), DuckDB, Jupyter Notebook

---

## 👤 Author
**Sal**
Data Analyst
