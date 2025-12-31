# 📊 Advanced Stock Price Prediction Dashboard

This project implements an intelligent dashboard to predict stock prices using advanced machine learning and deep learning models. It integrates financial data, technical indicators, and sentiment analysis from news sources.

---

## 🚀 Project Overview

- **Framework**: Streamlit for interactive dashboards  
- **Models**: LSTM, Gradient Boosting, Random Forest  
- **Data Sources**:  
  - Historical stock data from MySQL database and Yahoo Finance  
  - News sentiment from Typesense-powered News API  
- **Key Features**:  
  - Real-time stock price forecasting  
  - Technical indicator engineering (RSI, moving averages, volatility)  
  - Sentiment trend visualization  
  - Word cloud of latest company news  
  - VIX-based market sentiment indicator  
  - Interactive charts with Plotly and candlestick charts  

---

## 📁 File Structure

```bash
.
├── Stock_latest-LSTM-V2.py      # Version 2: Ensemble Model + Forecast
├── Stock_latest-LSTM-V3.py      # Version 3: LSTM + Sentiment & Forecasting UI
├── README.md
