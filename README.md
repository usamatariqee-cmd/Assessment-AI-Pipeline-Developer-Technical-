# Customer Plan Tier Prediction

This is a small project I built for an assessment. It predicts which plan tier a customer is on (Basic, Standard or Premium) using their transaction data, and then asks a local LLM to write a short summary of the result. The summary comes back as JSON and gets saved in `report.json`.

The dataset is small, so treat the accuracy as a rough guide, not a proper benchmark.

## How it works

The code is split into a few files, one for each stage. Each file imports from the one before it, so running `main.py` goes through the whole pipeline in order: `data_analysis.py` → `data_cleaning.py` → `modelling.py` → `llm_report.py`.

1. **Data analysis** (`data_analysis.py`): load `customer_transactions.csv` and look at the data (shape, summary stats, nulls, plots).
2. **Missing value** (`data_cleaning.py`): fix the one missing value in `Avg_Order_GBP` by filling it with the column mean.
3. **Outliers** (`data_cleaning.py`): cap the outliers in `Transactions` and `Total_Spend_GBP` using the IQR rule. I capped them instead of deleting rows because there isn't much data.
4. **Features** (`modelling.py`): use `Transactions`, `Total_Spend_GBP`, `Avg_Order_GBP` and `Support_Tickets` as features and `Plan_Tier` as the target.
5. **Split and scale** (`modelling.py`): split into train and test (60/40), scale the features with `StandardScaler` and encode the target with `LabelEncoder`. The scaler and encoder are fitted on the training data only and then applied to the test data.
6. **Model choice** (`modelling.py`): compare Logistic Regression, KNN and Random Forest using 3-fold cross validation. Random Forest scored best, so I used it.
7. **Prediction** (`llm_report.py`): `predict_customer()` takes one customer's values, predicts the tier and the probabilities, and sends them to the LLM.
8. **LLM summary** (`llm_report.py`): the LLM (Ollama, `llama3.2`) returns the feature values and a one sentence summary as structured JSON.
9. **Report** (`llm_report.py`): that JSON is saved as `report.json`.

## What you need

- Python 3.10 or newer
- [Ollama](https://ollama.com), which is free and runs on your own computer (no API key)
- The `llama3.2` model, about 2 GB
- These Python libraries: numpy, pandas, matplotlib, seaborn, scikit-learn, python-dotenv, langchain-core, langchain-ollama, langchain-openai (`llm_report.py` imports it, but it is only used if you switch to an OpenAI model)

## Setup

Clone the repo and go into the folder:

```
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

Make a virtual environment and install the libraries. On Windows:

```
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Mac or Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install Ollama from ollama.com. On Windows you can also use `winget install Ollama.Ollama`. Open a new terminal afterwards (otherwise the `ollama` command isn't found) and download the model:

```
ollama pull llama3.2
```

Put `customer_transactions.csv` in the same folder as `main.py` and run the scripts from that folder, because the data is read from the current folder. It needs these columns: `Last_Active_Date`, `Transactions`, `Total_Spend_GBP`, `Avg_Order_GBP`, `Support_Tickets` and `Plan_Tier`. (`Last_Active_Date` isn't used by the model.)

## Running it

Make sure Ollama is running in the background, then:

```
python main.py
```

It prints the data info, the accuracy scores and the prediction, and creates `report.json`.

To try your own customer, change the last line of `main.py`:

```python
predict_customer(25, 3000, 120, 2)
# order: transactions, total_spend, avg_order, support_tickets
```

Try to keep the average order close to total spend divided by transactions (3000 / 25 = 120), otherwise the data looks odd and the summary will too.

## Example output

```json
{
  "Transactions": 25,
  "Total_Spend_GBP": 3000,
  "Avg_Order_GBP": 120,
  "Support_Tickets": 2,
  "summary": "This customer has a moderate number of orders and spend, so the model predicts the Standard tier."
}
```

The summary is written by the LLM and will be a bit different every time.

## Results

From my run:

- Logistic Regression: 83.3%
- KNN: 66.7%
- Random Forest: 91.7% (cross validation)
- Random Forest on the test set: 87.5%

With so little data these numbers can change a lot if you change the split.

## Problems I ran into

- **`ollama` is not recognized**: Ollama isn't installed, or the terminal was open before I installed it. Install it and open a new terminal.
- **Connection refused (WinError 10061)**: Ollama isn't running. Start the app or run `ollama serve`.
- **Model not found**: run `ollama pull llama3.2`.
- **Very slow or out of memory**: try a smaller model like `llama3.2:1b` and change the name in `llm_report.py`.
- **Bad or missing JSON from the LLM**: small models sometimes get this wrong. A bigger model such as `llama3.1:8b` works better.
- **No plot windows**: the code uses the `Agg` backend, so plots don't pop up. Add `plt.savefig("name.png")` in `data_analysis.py` or `data_cleaning.py` if you want to save them.
- **`FileNotFoundError` for the CSV**: run `python main.py` from the folder that contains `customer_transactions.csv`.

## Using a different LLM

Only the `llm = ChatOllama(...)` line in `llm_report.py` needs to change. Any LangChain chat model that supports `with_structured_output` should work. If you use one that needs an API key, put the key in a `.env` file and don't commit it.

## Files

- `main.py`: run this one. It calls `predict_customer()`
- `data_analysis.py`: loads the data and makes the plots
- `data_cleaning.py`: fills the missing value and caps the outliers
- `modelling.py`: features, train/test split, scaling, model comparison and the Random Forest
- `llm_report.py`: `predict_customer()`, the LLM summary and `report.json`
- `customer_transactions.csv`: the data
- `requirements.txt`: Python libraries
- `report.json`: created when you run the script
