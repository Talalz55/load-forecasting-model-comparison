# Load forecasting model comparison

Comparing models for next-hour electricity load forecasting, based on Chapters 1, 3 and 5 of
*Machine Learning for Time Series Forecasting with Python* by Francesca Lazzeri (Wiley, 2020).

## Results

Gradient boosting did best, with 0.77% MAPE on the test set. Just repeating the last hour's value gives 3.87%.

| Model | Val MAPE | Test MAPE | Test MAE | Test RMSE |
|---|---|---|---|---|
| Gradient boosting | 0.65% | 0.77% | 25.6 | 36.7 |
| Random forest | 0.77% | 0.99% | 33.1 | 50.0 |
| GRU, 24 h window + hour of day | 0.90% | 1.06% | 36.0 | 51.7 |
| Linear regression | 1.14% | 1.06% | 35.8 | 49.0 |
| LSTM, load + temp (book setup) | 1.49% | 1.45% | 49.5 | 69.8 |
| GRU, load + temp (book) | 1.60% | 1.53% | 52.4 | 75.7 |
| GRU, load only (book) | 1.62% | 1.51% | 51.9 | 74.4 |
| Naive: same as last hour | 3.97% | 3.87% | 127.2 | 167.4 |
| Naive: same hour yesterday | 3.97% | 4.80% | 158.6 | 216.2 |

Sorted by validation MAPE, since that's what was used to pick the best model. The GRU / LSTM scores are
averaged over 3 runs with different seeds. MAE and RMSE are in the same units as the load column.

![Test MAPE by model](chart_model_errors.png)

## Data and setup

- Data: GEFCom2014 hourly load and temperature, 2012 to 2014 (the same `energy.csv` the book uses).
  The notebook downloads it if it's not in the folder.
- Each model predicts the load one hour ahead, using only data up to the current hour.
- Same split as the book: train up to Aug 2014, validation Sep-Oct 2014, test Nov-Dec 2014.
- Features from Chapter 3: hour, day of week, month, weekend flag, load and temperature lags (1-8 h),
  load 24 h and 1 week back, and the mean / min / max of the last 6 hours.
- GRU and LSTM set up like Chapter 5: 6-hour windows, MinMax scaling fit on the training data, RMSprop,
  MSE loss, batch size 32, early stopping with patience 5.

The two GRUs come from the Chapter 5 code. The LSTM uses the same setup (the chapter covers LSTMs, but its code
only builds a GRU). Gradient boosting, random forest, linear regression and the 24-hour GRU were added for comparison.

## Takeaways

- Gradient boosting was the best on both validation and test, and in both test months.
- All models beat the two baselines easily.
- Giving the model more history helped more than switching models. The book's GRU only sees 6 hours (about 1.5%);
  with 24 hours and the hour of day it got down to 1.06%.
- Past temperature didn't really help for next-hour forecasts (1.51% without it, 1.53% with it).

## Notes

- The GRU and LSTM are written in NumPy (same equations and defaults as Keras), so the notebook runs without
  TensorFlow. There's a gradient check to make sure the backprop is right, and the last cell trains the book's GRU
  in Keras as a cross-check if TensorFlow is installed (e.g. on Colab).
- Two fixes compared to the book's code: day of week uses `.dayofweek` instead of `.day`, and the scaler used to
  convert predictions back to load is fit on the unscaled training data.

## Running it

Easiest is Google Colab: upload the notebook and do Runtime > Run all (takes about 5 min).

Locally (Python 3.10+):

```bash
pip install -r requirements.txt
jupyter lab Load_Forecasting_Model_Comparison.ipynb
```

## Files

- `Load_Forecasting_Model_Comparison.ipynb`: all the code and outputs
- `model_comparison_results.csv`: scores for every model
- `chart_model_errors.png`, `chart_forecast_week.png`: charts
- `requirements.txt`: packages needed

## References

- Lazzeri, F. (2020). *Machine Learning for Time Series Forecasting with Python*. Wiley.
  Book code: https://github.com/FrancescaLazzeri/Machine-Learning-for-Time-Series-Forecasting
- Hong, T. et al. (2016). Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond.
  *International Journal of Forecasting*, 32(3), 896-913.
