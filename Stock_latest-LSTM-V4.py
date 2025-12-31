import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import pickle
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sqlalchemy import create_engine
import warnings
warnings.filterwarnings('ignore')
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import yfinance as yf
from textblob import TextBlob
import requests
import holidays
from wordcloud import WordCloud
import os
import logging

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
tf.get_logger().setLevel(logging.ERROR)

# Page configuration
st.set_page_config(page_title="Advanced Stock Price Predictor-V4", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .sentiment-card-positive {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 10px 25px rgba(17, 153, 142, 0.3);
        margin: 10px 0;
        text-align: center;
        transition: transform 0.3s ease;
    }
    
    .sentiment-card-negative {
        background: linear-gradient(135deg, #ff416c 0%, #ff4757 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 10px 25px rgba(255, 65, 108, 0.3);
        margin: 10px 0;
        text-align: center;
        transition: transform 0.3s ease;
    }
    
    .sentiment-card-neutral {
        background: linear-gradient(135deg, #74b9ff 0%, #0984e3 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 10px 25px rgba(116, 185, 255, 0.3);
        margin: 10px 0;
        text-align: center;
        transition: transform 0.3s ease;
    }
    
    .sentiment-card-positive:hover, .sentiment-card-negative:hover, .sentiment-card-neutral:hover {
        transform: translateY(-5px);
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 25px;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
</style>
""", unsafe_allow_html=True)
# Initialize session state
if 'sentiment_data' not in st.session_state:
    st.session_state.sentiment_data = {}

# Database connection
@st.cache_resource
def get_database_connection():
    try:
        DB_USER = "read-only-user"
        DB_PASSWORD = "75qN5Oqyx2s7Ozc"
        DB_HOST = "34.100.233.227"
        DB_PORT = "3306"
        DB_NAME = "nova_prod"
        
        engine = create_engine(f"mysql+mysqlconnector://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}")
        return engine
    except Exception as e:
        st.error(f"Database connection failed: {e}")
        return None

# Fixed: Use pd.Timedelta for proper Timestamp handling
def get_next_trading_day(date):
    """Get the next trading day (excludes weekends and US holidays)"""
    us_holidays = holidays.US()
    next_date = pd.Timestamp(date)  # Ensure it's a Timestamp
    while True:
        next_date = next_date + pd.Timedelta(days=1)  # Fixed Timestamp error
        if next_date.weekday() < 5 and next_date not in us_holidays:
            return next_date

def is_trading_day(date):
    """Check if a date is a trading day"""
    us_holidays = holidays.US()
    return date.weekday() < 5 and date not in us_holidays

def filter_trading_days(df):
    """Filter dataframe to include only trading days"""
    us_holidays = holidays.US()
    df = df[df['datetime'].dt.weekday < 5]
    df = df[~df['datetime'].dt.date.isin(us_holidays)]
    return df

# Sentiment Analysis
@st.cache_data(ttl=900)  # Cache for 15 minutes
def get_newsapi_sentiment(symbol, days=7):
    try:
        api_key = "NHAYhtkThbpAtxpBemD4AKPc9loguxqT"
        if not api_key:
            return 0.0, [], [], ""
        
        sentiment_trend = []
        article_list = []
        all_text = []
        
        end_date = datetime.now()
        start_date = end_date - pd.Timedelta(days=30)  # Corrected line
        
        base_url = f"https://h3ques1ic9vt6z4rp-1.a1.typesense.net/collections/company_news_collection/documents/{symbol}"
        params = {
            'filter_by': f"Datetime:>{int(start_date.timestamp())}",
            'per_page': 15,
            'x-typesense-api-key': api_key
        }
        response = requests.get(base_url, params=params, timeout=10)
        response.raise_for_status()
        
        data = response.json()
        articles = data.get('News', [])
        
        seven_days_ago = (datetime.now() - pd.Timedelta(days=7)).timestamp()
        relevant_articles = [article for article in articles if article.get('Datetime', 0) >= seven_days_ago]
        
        if not relevant_articles:
            for i in range(days):
                date = (datetime.now() - pd.Timedelta(days=i)).strftime('%Y-%m-%d')
                sentiment_trend.append({'date': date, 'sentiment': 0.0})
            return 0.0, [], sentiment_trend, ""
        
        daily_sentiments = {}
        for article in relevant_articles[:15]:
            title = article.get('Headline', '')
            description = article.get('Summary', '')
            text = f"{title} {description}"
            article_date = datetime.fromtimestamp(int(article.get('Datetime', 0))).strftime('%Y-%m-%d')
            
            if text.strip():
                blob = TextBlob(text)
                sentiment = blob.sentiment.polarity
                if article_date not in daily_sentiments:
                    daily_sentiments[article_date] = []
                daily_sentiments[article_date].append(sentiment)
                all_text.append(text)
                article_list.append({
                    'title': title,
                    'sentiment': sentiment,
                    'publishedAt': datetime.fromtimestamp(int(article.get('Datetime', 0))),
                    'source': article.get('Source', 'Unknown'),
                    'url': article.get('Url', ''),
                    'intensity': 'Strong' if abs(sentiment) > 0.3 else 'Moderate' if abs(sentiment) > 0.1 else 'Weak'
                })
        
        for i in range(days):
            date = (datetime.now() - pd.Timedelta(days=i)).strftime('%Y-%m-%d')
            sentiments = daily_sentiments.get(date, [])  # Corrected line
            sentiment_trend.append({
                'date': date,
                'sentiment': np.mean(sentiments) if sentiments else 0.0
            })
        
        avg_sentiment = np.mean([s['sentiment'] for s in sentiment_trend if s['sentiment'] != 0.0]) if any(s['sentiment'] != 0.0 for s in sentiment_trend) else 0.0
        wordcloud_text = ' '.join(all_text)
        
        return avg_sentiment, article_list, sentiment_trend, wordcloud_text
    
    except Exception as e:
        st.warning(f"Sentiment analysis failed: {str(e)}")
        return 0.0, [], [], ""

# Market Sentiment (VIX)
@st.cache_data(ttl=1800)
def get_market_sentiment_indicators():
    try:
        vix = yf.download("^VIX", period="5d", interval="1d")
        current_vix = vix['Close'].iloc[-1] if not vix.empty else 20
        vix_sentiment = max(-1, min(1, (30 - current_vix) / 20))
        return {'vix_sentiment': vix_sentiment, 'vix_value': current_vix}
    except:
        return {'vix_sentiment': 0.0, 'vix_value': 20.0}

# Fixed: Load data with daily refresh
@st.cache_data(ttl=86400)  # Cache for 1 day to match daily updates
def load_data():
    try:
        engine = get_database_connection()
        if engine is None:
            return None
        
        df = pd.read_sql("SELECT * FROM nova_prod.lambda_stock_candles WHERE exchange_symbol='XNAS' ORDER BY datetime DESC;", con=engine)
        
        columns_to_drop = ['code', 'daily_market_cap', 'exchange_symbol', 'resolution', 's']
        df = df.drop([col for col in columns_to_drop if col in df.columns], axis=1)
        df['datetime'] = pd.to_datetime(df['datetime'])
        
        df = df.sort_values(by=['company_symbol', 'datetime'])
        df = filter_trading_days(df)
        
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

# Improved feature engineering
def create_technical_features(df):
    """Create technical indicators"""
    df_tech = df.copy()
    
    df_tech['price_change'] = df_tech['c'].pct_change()
    df_tech['price_volatility'] = df_tech['price_change'].rolling(window=10, min_periods=3).std()
    df_tech['volume_change'] = df_tech['v'].pct_change()
    df_tech['volume_ma'] = df_tech['v'].rolling(window=10, min_periods=3).mean()
    df_tech['volume_ratio'] = df_tech['v'] / df_tech['volume_ma']
    
    for window in [5, 10, 20]:
        df_tech[f'ma_{window}'] = df_tech['c'].rolling(window=window, min_periods=max(1, window//2)).mean()
    
    delta = df_tech['c'].diff()
    gain = delta.where(delta > 0, 0)
    loss = (-delta.where(delta < 0, 0))
    avg_gain = gain.rolling(window=14, min_periods=7).mean()
    avg_loss = loss.rolling(window=14, min_periods=7).mean()
    rs = avg_gain / avg_loss
    df_tech['rsi'] = 100 - (100 / (1 + rs))
    df_tech['rsi'] = df_tech['rsi'].fillna(50)
    
    df_tech['day_of_week'] = df_tech['datetime'].dt.dayofweek
    df_tech['month'] = df_tech['datetime'].dt.month
    df_tech['quarter'] = df_tech['datetime'].dt.quarter
    
    return df_tech

# Fixed: Improved data preparation
def prepare_training_data(df_company, symbol, include_sentiment=True):
    """Prepare data for training"""
    if len(df_company) < 50:
        st.error(f"Insufficient data for {symbol}. Need at least 50 records.")
        return None
    
    df_work = df_company.sort_values('datetime').reset_index(drop=True)
    df_features = create_technical_features(df_work)
    
    if include_sentiment:
        try:
            sentiment_score, _, _, _ = get_newsapi_sentiment(symbol)
            market_sentiment = get_market_sentiment_indicators()
            df_features['sentiment'] = sentiment_score
            df_features['market_sentiment'] = market_sentiment['vix_sentiment']
        except:
            df_features['sentiment'] = 0.0
            df_features['market_sentiment'] = 0.0
    
    feature_columns = [
        'price_change', 'price_volatility', 'volume_change', 'volume_ratio',
        'ma_5', 'ma_10', 'ma_20', 'rsi', 'day_of_week', 'month', 'quarter'
    ]
    if include_sentiment:
        feature_columns.extend(['sentiment', 'market_sentiment'])
    
    df_features = df_features.replace([np.inf, -np.inf], np.nan)
    for col in feature_columns:
        if col in df_features.columns:
            df_features[col] = df_features[col].fillna(df_features[col].median())
    
    df_clean = df_features.dropna(subset=feature_columns + ['c'])
    if len(df_clean) < 30:
        st.error(f"Insufficient clean data after preprocessing.")
        return None
    
    return df_clean[['datetime', 'c'] + feature_columns]

# Improved LSTM model
def create_lstm_model(sequence_length, n_features):
    """Create LSTM model with increased capacity"""
    model = Sequential([
        LSTM(100, return_sequences=True, input_shape=(sequence_length, n_features)),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(25),
        Dense(1)
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    return model

# Fixed: Forecasting with proper date handling
def generate_forecast(models, scalers, last_data, feature_columns, forecast_days, last_date):
    """Generate forecast with proper future dates"""
    lstm_model, gb_model, rf_model = models
    feature_scaler, target_scaler = scalers
    
    forecasts = []
    forecast_dates = []
    current_date = last_date
    current_sequence = last_data.copy()
    
    for _ in range(forecast_days):
        next_date = get_next_trading_day(current_date)
        lstm_input = current_sequence.reshape(1, len(current_sequence), len(feature_columns))
        lstm_pred = lstm_model.predict(lstm_input, verbose=0)[0, 0]
        
        gb_pred = gb_model.predict(current_sequence[-1:].reshape(1, -1))[0]
        rf_pred = rf_model.predict(current_sequence[-1:].reshape(1, -1))[0]
        
        ensemble_pred = 0.5 * lstm_pred + 0.3 * gb_pred + 0.2 * rf_pred
        forecast_price = target_scaler.inverse_transform([[ensemble_pred]])[0, 0]
        
        forecasts.append(forecast_price)
        forecast_dates.append(next_date)
        
        new_features = current_sequence[-1].copy()
        new_features[feature_columns.index('day_of_week')] = next_date.weekday()
        new_features[feature_columns.index('month')] = next_date.month
        new_features[feature_columns.index('quarter')] = (next_date.month - 1) // 3 + 1
        
        current_sequence = np.vstack([current_sequence[1:], new_features.reshape(1, -1)])
        current_date = next_date
    
    return forecasts, forecast_dates

# Model evaluation
def evaluate_model(y_true, y_pred):
    """Evaluate model performance"""
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    directional_accuracy = np.mean(np.sign(np.diff(y_true)) == np.sign(np.diff(y_pred))) * 100 if len(y_true) > 1 else 0.0
    
    return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R2': r2, 'Directional_Accuracy': directional_accuracy}

# Sidebar with refresh option
st.sidebar.title(" Company Search")
if st.sidebar.button("Refresh Data"):
    st.cache_data.clear()  # Clear cache for fresh data
    st.rerun()  # Rerun app to reload data

df = load_data()
if df is not None:
    companies = sorted(df['company_symbol'].unique())
    selected_company = st.sidebar.selectbox("Select Company:", companies, key="company_selector")
    latest_date = df['datetime'].max()
    st.sidebar.info(f"Data updated: {latest_date.strftime('%Y-%m-%d')}")
else:
    st.sidebar.write("Unable to load company data.")
    selected_company = None

st.sidebar.markdown("---")
st.sidebar.title(" Navigation")
page = st.sidebar.selectbox("Choose a page", ["Home", "Data Analysis", "Sentiment Analysis", "Forecasting"])

st.title(" Advanced Stock Price Prediction Dashboard - V4")

# Home Page
if page == "Home":
    if df is not None:
        st.subheader(" Dataset Overview")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Records", len(df))
        with col2:
            st.metric("Unique Companies", df['company_symbol'].nunique())
        with col3:
            st.metric("Date Range", f"{df['datetime'].min().date()} to {df['datetime'].max().date()}")
        with col4:
            st.metric("Features", len(df.columns))
        
        st.markdown("###  Key Features")
        st.markdown("""
        - ** Ensemble Model**: Combines LSTM, Gradient Boosting, and Random Forest
        - ** Real-time Sentiment Analysis**: Multi-day sentiment trends
        - ** Technical Indicators**: RSI, Moving Averages
        - ** Trading Days Only**: Excludes weekends and holidays
        - ** Market Sentiment**: VIX-based indicators
        - ** Daily Data Updates**: Fresh data every day
        """)
        st.dataframe(df.head(), use_container_width=True)

# Data Analysis Page
elif page == "Data Analysis":
    st.header(" Data Analysis")
    if df is None or selected_company is None:
        st.warning("Please select a company and ensure data is loaded.")
        st.stop()
    
    df_company = df[df['company_symbol'] == selected_company].copy()
    
    tab1, tab2 = st.tabs(["📈 Price Trends", "🕯️ Candlestick Chart"])
    
    with tab1:
        st.subheader(f"Price Trends - {selected_company}")
        fig = px.line(df_company, x='datetime', y='c', title=f"{selected_company} Closing Price Over Time")
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader(f"Candlestick Chart - {selected_company}")
        fig = go.Figure(data=[go.Candlestick(x=df_company['datetime'], open=df_company['o'], high=df_company['h'], low=df_company['l'], close=df_company['c'])])
        fig.update_layout(title=f'{selected_company} - Candlestick Chart', xaxis_title='Date', yaxis_title='Price', xaxis_rangeslider_visible=False, template='plotly_white')
        st.plotly_chart(fig, use_container_width=True)

# Sentiment Analysis Page
elif page == "Sentiment Analysis":
    st.header(" Advanced Sentiment Analysis")
    if selected_company is None:
        st.warning("Please select a company from the sidebar.")
        st.stop()
    
    st.subheader(f"Sentiment Analysis for {selected_company}")
    with st.spinner("Fetching sentiment data..."):
        sentiment_score, articles, sentiment_trend, wordcloud_text = get_newsapi_sentiment(selected_company)
        market_sentiment = get_market_sentiment_indicators()

    col1, col2 = st.columns(2)
    with col1:
        sentiment_label = "POSITIVE" if sentiment_score > 0.1 else "NEGATIVE" if sentiment_score < -0.1 else "NEUTRAL"
        st.metric("Company Sentiment", sentiment_label, f"{sentiment_score:.3f}")
    with col2:
        market_label = "FEAR" if market_sentiment['vix_value'] > 25 else "GREED" if market_sentiment['vix_value'] < 15 else "NEUTRAL"
        st.metric("Market Sentiment", market_label, f"VIX: {market_sentiment['vix_value']:.2f}")

    if sentiment_trend:
        trend_df = pd.DataFrame(sentiment_trend)
        fig = px.line(trend_df, x='date', y='sentiment', title='Sentiment Trend (Last 7 Days)')
        st.plotly_chart(fig, use_container_width=True)

# Forecasting Page
elif page == "Forecasting":
    st.header("Stock Price Forecasting")
    if df is None or selected_company is None:
        st.warning("Please select a company and ensure data is loaded.")
        st.stop()
    
    df_company = df[df['company_symbol'] == selected_company].copy()
    
    if len(df_company) < 50:
        st.error(f"Insufficient data for {selected_company}. Need at least 50 records.")
        st.stop()
    
    col1, col2 = st.columns(2)
    with col1:
        forecast_days = st.slider("Forecast Days", 1, 15, 7)
    with col2:
        include_sentiment = st.checkbox("Include Sentiment Analysis", value=True)
    
    if st.button(" Generate Forecast", type="primary"):
        progress_bar = st.progress(0)
        
        try:
            # Prepare data
            st.info("Preparing data...")
            progress_bar.progress(20)
            df_prepared = prepare_training_data(df_company, selected_company, include_sentiment)
            if df_prepared is None:
                st.stop()
            
            feature_columns = [col for col in df_prepared.columns if col not in ['datetime', 'c']]
            train_size = int(len(df_prepared) * 0.8)
            train_data = df_prepared.iloc[:train_size]
            test_data = df_prepared.iloc[train_size:]
            
            X_train = train_data[feature_columns].values
            y_train = train_data['c'].values
            X_test = test_data[feature_columns].values
            y_test = test_data['c'].values
            
            # Scale data
            st.info("Scaling data...")
            progress_bar.progress(40)
            feature_scaler = StandardScaler()
            target_scaler = StandardScaler()
            X_train_scaled = feature_scaler.fit_transform(X_train)
            X_test_scaled = feature_scaler.transform(X_test)
            y_train_scaled = target_scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
            y_test_scaled = target_scaler.transform(y_test.reshape(-1, 1)).flatten()
            
            # Prepare sequences
            sequence_length = 10  # Increased for better pattern capture
            def create_sequences(X, y, seq_length):
                X_seq, y_seq = [], []
                for i in range(len(X) - seq_length):
                    X_seq.append(X[i:i+seq_length])
                    y_seq.append(y[i+seq_length])
                return np.array(X_seq), np.array(y_seq)
            
            X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, sequence_length)
            X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test_scaled, sequence_length)
            
            # Train models
            st.info("Training models...")
            progress_bar.progress(60)
            lstm_model = create_lstm_model(sequence_length, len(feature_columns))
            early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
            lstm_model.fit(X_train_seq, y_train_seq, epochs=50, batch_size=32, verbose=0,
                          validation_data=(X_test_seq, y_test_seq), callbacks=[early_stopping])
            
            gb_model = GradientBoostingRegressor(n_estimators=100, random_state=42)
            gb_model.fit(X_train_scaled, y_train_scaled)
            
            rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
            rf_model.fit(X_train_scaled, y_train_scaled)
            
            # Evaluate
            st.info("Evaluating models...")
            progress_bar.progress(80)
            lstm_pred = lstm_model.predict(X_test_seq, verbose=0).flatten()
            gb_pred = gb_model.predict(X_test_scaled[sequence_length:])
            rf_pred = rf_model.predict(X_test_scaled[sequence_length:])
            ensemble_pred = 0.5 * lstm_pred + 0.3 * gb_pred + 0.2 * rf_pred
            
            lstm_pred_orig = target_scaler.inverse_transform(lstm_pred.reshape(-1, 1)).flatten()
            gb_pred_orig = target_scaler.inverse_transform(gb_pred.reshape(-1, 1)).flatten()
            rf_pred_orig = target_scaler.inverse_transform(rf_pred.reshape(-1, 1)).flatten()
            ensemble_pred_orig = target_scaler.inverse_transform(ensemble_pred.reshape(-1, 1)).flatten()
            y_test_orig = target_scaler.inverse_transform(y_test_seq.reshape(-1, 1)).flatten()
            
            evaluation_results = {
                'LSTM': evaluate_model(y_test_orig, lstm_pred_orig),
                'Gradient Boosting': evaluate_model(y_test_orig, gb_pred_orig),
                'Random Forest': evaluate_model(y_test_orig, rf_pred_orig),
                'Ensemble': evaluate_model(y_test_orig, ensemble_pred_orig)
            }
            st.subheader(" Model Performance")
            st.dataframe(pd.DataFrame(evaluation_results).T, use_container_width=True)
            
            # Plot Actual vs LSTM Prediction for Test Set
            st.subheader(" Actual vs LSTM Prediction (Test Set)")
            test_dates = df_prepared['datetime'].iloc[train_size + sequence_length :]
            plot_df = pd.DataFrame({
                'Date': test_dates,
                'Actual': y_test_orig,
                'LSTM_Prediction': lstm_pred_orig
            })
            fig_actual_vs_pred = px.line(plot_df, x='Date', y=['Actual', 'LSTM_Prediction'], title=f'{selected_company} - Actual vs LSTM Prediction (Test Set)')
            st.plotly_chart(fig_actual_vs_pred, use_container_width=True)
            
            # Forecast
            st.info("Generating forecast...")
            progress_bar.progress(90)
            last_sequence = X_test_scaled[-sequence_length:]
            models = (lstm_model, gb_model, rf_model)
            scalers = (feature_scaler, target_scaler)
            last_date = df_prepared['datetime'].iloc[-1]
            
            forecasts, forecast_dates = generate_forecast(models, scalers, last_sequence, feature_columns, forecast_days, last_date)
            
            forecast_df = pd.DataFrame({'Date': forecast_dates, 'Forecasted Price': forecasts})
            historical_data = df_prepared[['datetime', 'c']].tail(30).rename(columns={'datetime': 'Date', 'c': 'Price'})
            forecast_data = pd.DataFrame({'Date': forecast_dates, 'Price': forecasts, 'Type': 'Forecast'})
            historical_data['Type'] = 'Historical'
            
            plot_data = pd.concat([historical_data, forecast_data], ignore_index=True)
            fig_forecast = px.line(plot_data, x='Date', y='Price', color='Type', title=f'{selected_company} - Historical and Forecasted Prices')
            fig_forecast.add_vline(x=last_date, line_dash="dash", line_color="red")
            st.plotly_chart(fig_forecast, use_container_width=True)
            
            st.subheader(" Forecasted Prices")
            forecast_df['Date'] = forecast_df['Date'].dt.strftime('%Y-%m-%d')
            st.dataframe(forecast_df, use_container_width=True)
            
            progress_bar.progress(100)
            st.success("Forecast generated successfully!")
        
        except Exception as e:
            st.error(f"Error during forecasting: {str(e)}")
            progress_bar.empty()
            st.stop()