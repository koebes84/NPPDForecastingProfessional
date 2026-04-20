# ForecastIQ Hybrid

Hybrid weekly forecasting app covering multiple demand patterns:
- Smooth demand
- Seasonal demand
- Intermittent demand
- Lumpy demand

## Included features
- Pareto top-N selection
- Automatic demand-pattern classification
- Model pool by demand pattern
- Bias and tracking signal
- Rolling backtest
- Confidence band
- Exception flags
- CSV export

## Models included
- Croston
- TSB
- SBA
- ADIDA
- Moving Average
- Holt-Winters
- ARIMA

## Input columns
- date
- sku
- category
- sales or volume
- optional promo flag

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
