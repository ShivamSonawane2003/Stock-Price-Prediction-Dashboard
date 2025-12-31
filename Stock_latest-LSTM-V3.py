import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sqlalchemy import create_engine
import warnings
warnings.filterwarnings('ignore')
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
import yfinance as yf
from textblob import TextBlob
import requests
import holidays
from wordcloud import WordCloud

# Page configuration
st.set_page_config(page_title="Advanced Stock Price Predictor", layout="wide")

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

# Load data
@st.cache_data(ttl=86400)  # Refresh daily
def load_data():
    try:
        engine = get_database_connection()
        if engine is None:
            return None
        df = pd.read_sql("SELECT * FROM nova_prod.lambda_stock_candles where exchange_symbol='XNAS';", con=engine)
        columns_to_drop = ['code', 'daily_market_cap', 'exchange_symbol', 'resolution', 's']
        df = df.drop([col for col in columns_to_drop if col in df.columns], axis=1)
        df['datetime'] = pd.to_datetime(df['datetime'])
        df = df.sort_values(by=['company_symbol', 'datetime'])
        df = filter_trading_days(df)
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

# Fetch up-to-date data
def get_up_to_date_data(df, selected_company):
    df_company = df[df['company_symbol'] == selected_company].copy()
    if not df_company.empty:
        last_date = df_company['datetime'].max()
        today = datetime.now().replace(tzinfo=None)  # Make today timezone-naive
        st.write(f"Last database date for {selected_company}: {last_date.date()}")
        if last_date < today - timedelta(days=1):
            try:
                ticker = yf.Ticker(selected_company)
                new_data = ticker.history(start=last_date.date() + timedelta(days=1), end=today.date())
                if not new_data.empty:
                    new_data = new_data.reset_index()
                    new_data['company_symbol'] = selected_company
                    new_data = new_data.rename(columns={
                        'Date': 'datetime',
                        'Open': 'o',
                        'High': 'h',
                        'Low': 'l',
                        'Close': 'c',
                        'Volume': 'v'
                    })
                    new_data = new_data[['company_symbol', 'datetime', 'o', 'h', 'l', 'c', 'v']]
                    new_data['datetime'] = pd.to_datetime(new_data['datetime']).dt.tz_localize(None)  # Ensure new data is timezone-naive
                    st.write(f"Fetched new data for {selected_company} from {new_data['datetime'].min().date()} to {new_data['datetime'].max().date()}")
                    df_company = pd.concat([df_company, new_data], ignore_index=True)
                    df_company = df_company.sort_values('datetime')
                    df_company = df_company.drop_duplicates(subset=['datetime'], keep='last')
                    df_company = filter_trading_days(df_company)
                    st.write(f"Updated data range for {selected_company}: {df_company['datetime'].min().date()} to {df_company['datetime'].max().date()}")
                else:
                    st.warning(f"No new data available from Yahoo Finance for {selected_company}.")
            except Exception as e:
                st.warning(f"Failed to fetch latest data for {selected_company}: {e}")
        else:
            st.write(f"Database data for {selected_company} is up-to-date as of {last_date.date()}.")
    return df_company

# Trading day handler
def get_next_trading_day(date):
    us_holidays = holidays.US()
    while True:
        date += timedelta(days=1)
        if date.weekday() < 5 and date not in us_holidays:
            return date

def filter_trading_days(df):
    us_holidays = holidays.US()
    df = df[df['datetime'].dt.weekday < 5]
    df = df[~df['datetime'].dt.date.isin(us_holidays)]
    return df

# Sentiment Analysis with NewsAPI
@st.cache_data(ttl=1800)
def get_newsapi_sentiment(symbol, days=7):
    try:
        api_key = "NHAYhtkThbpAtxpBemD4AKPc9loguxqT"  
        if not api_key:
            raise ValueError("Typesense API key is missing.")
        
        sentiment_trend = []
        article_list = []
        all_text = []
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=30)
        
        base_url = f"https://h3ques1ic9vt6z4rp-1.a1.typesense.net/collections/company_news_collection/documents/{symbol}"
        params = {
            'filter_by': f"Datetime:>{int(start_date.timestamp())}",
            'per_page': 15,
            'x-typesense-api-key': api_key
        }
        response = requests.get(base_url, params=params)
        response.raise_for_status()
        
        data = response.json()
        articles = data.get('News', [])
        
        seven_days_ago = (datetime.now() - timedelta(days=7)).timestamp()
        relevant_articles = [article for article in articles if article.get('Datetime', 0) >= seven_days_ago]
        
        if not relevant_articles:
            for i in range(days):
                date = (datetime.now() - timedelta(days=i)).strftime('%Y-%m-%d')
                sentiment_trend.append({
                    'date': date,
                    'sentiment': 0.0
                })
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
            date = (datetime.now() - timedelta(days=i)).strftime('%Y-%m-%d')
            sentiments = daily_sentiments.get(date, [])
            sentiment_trend.append({
                'date': date,
                'sentiment': np.mean(sentiments) if sentiments else 0.0
            })
        
        avg_sentiment = np.mean([s['sentiment'] for s in sentiment_trend if s['sentiment'] != 0.0]) if any(s['sentiment'] != 0.0 for s in sentiment_trend) else 0.0
        wordcloud_text = ' '.join(all_text)
        
        return avg_sentiment, article_list, sentiment_trend, wordcloud_text
    
    except Exception as e:
        return 0.0, [], [], ""

# Market Sentiment (VIX)
@st.cache_data(ttl=3600)
def get_market_sentiment_indicators():
    try:
        vix = yf.download("^VIX", period="5d", interval="1d")
        current_vix = vix['Close'].iloc[-1] if not vix.empty else 20
        vix_sentiment = max(-1, min(1, (30 - current_vix) / 20))
        return {'vix_sentiment': vix_sentiment, 'vix_value': current_vix}
    except:
        return {'vix_sentiment': 0.0, 'vix_value': 20.0}

# Feature engineering
def engineer_features(df_company, symbol, include_sentiment=True):
    df = df_company.copy()
    
    # Basic price features
    df['price_change'] = df['c'].pct_change()
    df['price_volatility'] = df['price_change'].rolling(window=10).std()
    
    # Lag features
    for lag in [1, 2]:
        df[f'c_lag{lag}'] = df['c'].shift(lag)
    
    # Moving averages
    for window in [5, 10]:
        df[f'ma_{window}'] = df['c'].rolling(window=window).mean()
        df[f'ma_{window}_ratio'] = df['c'] / df[f'ma_{window}']
    
    # RSI
    delta = df['c'].diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # Volume ratio
    df['volume_sma'] = df['v'].rolling(window=10).mean()
    df['volume_ratio'] = df['v'] / df['volume_sma']
    
    # Sentiment features only for the last row
    if include_sentiment:
        sentiment_score, _, _, _ = get_newsapi_sentiment(symbol)
        df['sentiment_score'] = 0.0
        df.iloc[-1, df.columns.get_loc('sentiment_score')] = sentiment_score
        market_sentiment = get_market_sentiment_indicators()
        df['market_sentiment'] = 0.0
        df.iloc[-1, df.columns.get_loc('market_sentiment')] = market_sentiment['vix_sentiment']
    
    df = df.dropna()
    st.write(f"Data after feature engineering: {len(df)} rows, latest date: {df['datetime'].max().date()}")
    return df

# LSTM model
def create_lstm_model(input_shape, dropout_rate=0.2):
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=input_shape,
             kernel_regularizer=l2(0.001)),
        Dropout(dropout_rate),
        BatchNormalization(),
        LSTM(30, return_sequences=False, kernel_regularizer=l2(0.001)),
        Dropout(dropout_rate),
        Dense(25, activation='relu', kernel_regularizer=l2(0.001)),
        Dropout(dropout_rate),
        Dense(1, activation='linear')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.0005),
        loss='mse',
        metrics=['mae']
    )
    return model

# Data preparation
def prepare_lstm_data(data, target_column, sequence_length=30):
    feature_columns = ['c', 'price_change', 'price_volatility',
                      'c_lag1', 'c_lag2', 'ma_5', 'ma_10',
                      'ma_5_ratio', 'ma_10_ratio', 'rsi', 'volume_ratio']
    
    if 'sentiment_score' in data.columns:
        feature_columns.extend(['sentiment_score', 'market_sentiment'])
    
    available_features = [col for col in feature_columns if col in data.columns]
    
    if target_column not in available_features:
        raise ValueError(f"Target column '{target_column}' not found")
    
    feature_data = data[available_features].copy()
    feature_data = feature_data.fillna(method='ffill').fillna(method='bfill')
    
    # Separate scalers for features and target
    feature_scaler = MinMaxScaler(feature_range=(0, 1))
    target_scaler = MinMaxScaler(feature_range=(0, 1))
    
    target_data = feature_data[[target_column]].copy()
    feature_data_scaled = feature_scaler.fit_transform(feature_data.drop(columns=[target_column], errors='ignore'))
    target_data_scaled = target_scaler.fit_transform(target_data)
    
    # Combine scaled data
    scaled_data = np.hstack([feature_data_scaled, target_data_scaled])
    
    X, y = [], []
    target_idx = len(available_features) - 1
    
    for i in range(sequence_length, len(scaled_data)):
        X.append(scaled_data[i-sequence_length:i])
        y.append(scaled_data[i, target_idx])
    
    return np.array(X), np.array(y), feature_scaler, target_scaler, available_features

# Forecasting
def generate_forecast(model, feature_scaler, target_scaler, last_sequence, feature_columns, target_column, forecast_days, current_date):
    forecasts = []
    forecast_dates = []
    target_idx = feature_columns.index(target_column)
    
    current_sequence = last_sequence.copy()
    
    for day in range(forecast_days):
        next_pred = model.predict(current_sequence.reshape(1, len(current_sequence), len(feature_columns)), verbose=0)[0, 0]
        
        # Inverse transform the prediction
        dummy_target = np.array([[next_pred]])
        forecast_price = target_scaler.inverse_transform(dummy_target)[0, 0]
        forecasts.append(forecast_price)
        
        # Update sequence
        new_row = current_sequence[-1].copy()
        new_row[target_idx] = next_pred
        
        # Update other features
        for i, col in enumerate(feature_columns):
            if col != target_column:
                if 'ma_' in col or col in ['c_lag1', 'c_lag2']:
                    new_row[i] = next_pred
                elif col == 'v':
                    new_row[i] = new_row[i] * (0.95 + np.random.random() * 0.1)
                elif col in ['sentiment_score', 'market_sentiment']:
                    new_row[i] = current_sequence[-1, i]
        
        current_sequence = np.vstack([current_sequence[1:], new_row.reshape(1, -1)])
        
        current_date = get_next_trading_day(current_date)
        forecast_dates.append(current_date)
    
    return forecasts, forecast_dates

# Sidebar
st.sidebar.title("Company Search")
df = load_data()
if df is not None:
    companies = sorted(df['company_symbol'].unique())
    selected_company = st.sidebar.selectbox("Select Company:", companies, key="company_selector")
else:
    st.sidebar.write("Unable to load company data.")
    selected_company = None

# Navigation
st.sidebar.markdown("---")
st.sidebar.title("Navigation")
page = st.sidebar.selectbox("Choose a page", ["Home", "Data Analysis", "Sentiment Analysis", "Forecasting"])

# SENTIMENT ANALYSIS PAGE
if page == "Sentiment Analysis":
    st.header("Advanced Sentiment Analysis")
    
    if selected_company is None:
        st.warning("Please select a company from the sidebar.")
        st.stop()
    
    st.subheader(f"Sentiment Analysis for {selected_company}")
    
    with st.spinner("Fetching sentiment data..."):
        avg_sentiment, article_list, sentiment_trend, wordcloud_text = get_newsapi_sentiment(selected_company)
        market_sentiment = get_market_sentiment_indicators()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        sentiment_label = "POSITIVE" if avg_sentiment > 0.1 else "NEGATIVE" if avg_sentiment < -0.1 else "NEUTRAL"
        sentiment_color = "sentiment-card-positive" if avg_sentiment > 0.1 else "sentiment-card-negative" if avg_sentiment < -0.1 else "sentiment-card-neutral"
        
        st.markdown(f'''
        <div class="{sentiment_color}">
            <h3>Company Sentiment</h3>
            <h2>{sentiment_label}</h2>
            <p style="font-size: 1.2rem;">Score: {avg_sentiment:.3f}</p>
            <p>{len(article_list)} articles analyzed</p>
        </div>
        ''', unsafe_allow_html=True)
    
    with col2:
        market_label = "BULLISH" if market_sentiment['vix_sentiment'] > 0.1 else "BEARISH" if market_sentiment['vix_sentiment'] < -0.1 else "NEUTRAL"
        market_color = "sentiment-card-positive" if market_sentiment['vix_sentiment'] > 0.1 else "sentiment-card-negative" if market_sentiment['vix_sentiment'] < -0.1 else "sentiment-card-neutral"
        
        st.markdown(f'''
        <div class="{market_color}">
            <h3>Market Sentiment</h3>
            <h2>{market_label}</h2>
            <p style="font-size: 1.2rem;">VIX: {market_sentiment["vix_value"]:.1f}</p>
            <p>Volatility Index</p>
        </div>
        ''', unsafe_allow_html=True)
    
    with col3:
        combined_sentiment = (avg_sentiment + market_sentiment['vix_sentiment']) / 2
        combined_label = "POSITIVE" if combined_sentiment > 0.1 else "NEGATIVE" if combined_sentiment < -0.1 else "NEUTRAL"
        combined_color = "sentiment-card-positive" if combined_sentiment > 0.1 else "sentiment-card-negative" if combined_sentiment < -0.1 else "sentiment-card-neutral"
        
        st.markdown(f'''
        <div class="{combined_color}">
            <h3>Combined Sentiment</h3>
            <h2>{combined_label}</h2>
            <p style="font-size: 1.2rem;">Score: {combined_sentiment:.3f}</p>
            <p>Overall Outlook</p>
        </div>
        ''', unsafe_allow_html=True)
    
    # Sentiment trend plot
    st.subheader("Sentiment Trend")
    if sentiment_trend:
        trend_df = pd.DataFrame(sentiment_trend)
        fig = px.line(trend_df, x='date', y='sentiment', title='Daily Sentiment Trend')
        fig.update_layout(xaxis_title='Date', yaxis_title='Sentiment Score', template='plotly_white')
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.write("No sentiment trend data available.")
    
    # Word cloud
    st.subheader("News Word Cloud")
    if wordcloud_text:
        wordcloud = WordCloud(width=800, height=400, background_color='white').generate(wordcloud_text)
        plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        st.pyplot(plt)
    else:
        st.write("No word cloud data available.")
    
    # Articles table
    st.subheader("Recent News Articles")
    if article_list:
        articles_df = pd.DataFrame(article_list)
        articles_df['publishedAt'] = articles_df['publishedAt'].dt.strftime('%Y-%m-%d %H:%M:%S')
        articles_df = articles_df[['title', 'sentiment', 'intensity', 'source', 'publishedAt', 'url']]
        st.dataframe(articles_df, use_container_width=True)
    else:
        st.write("No recent articles available.")

# FORECASTING PAGE
elif page == "Forecasting":
    st.header("Advanced Stock Price Forecasting")
    
    if selected_company is None or df is None:
        st.warning("Please select a company from the sidebar.")
        st.stop()
    
    df_company = get_up_to_date_data(df, selected_company)
    
    if len(df_company) < 200:
        st.error(f"Not enough data for {selected_company}. Need at least 200 records for reliable predictions.")
        st.stop()
    
    st.subheader("Forecast Configuration")
    col1, col2, col3 = st.columns(3)
    with col1:
        forecast_days = st.slider("Forecast Days", 1, 30, 7)
    with col2:
        include_sentiment = st.checkbox("Include Sentiment Analysis", value=True)
    with col3:
        sequence_length = st.slider("Sequence Length", 10, 60, 30)
    
    if st.button("Generate Forecast", type="primary"):
        try:
            with st.spinner("Preparing features..."):
                df_company = engineer_features(df_company, selected_company, include_sentiment)
                
                if len(df_company) < sequence_length + 50:
                    st.error(f"Not enough data after feature engineering. Need at least {sequence_length + 50} records.")
                    st.stop()
            
            with st.spinner("Training LSTM model..."):
                target = 'c'
                X, y, feature_scaler, target_scaler, feature_columns = prepare_lstm_data(df_company, target, sequence_length)
                
                if len(X) < 50:
                    st.error("Not enough sequences for training.")
                    st.stop()
                
                split_idx = int(len(X) * 0.85)
                X_train, X_test = X[:split_idx], X[split_idx:]
                y_train, y_test = y[:split_idx], y[split_idx:]
                
                model = create_lstm_model((sequence_length, len(feature_columns)))
                
                early_stopping = EarlyStopping(
                    monitor='val_loss',
                    patience=15,
                    restore_best_weights=True,
                    verbose=1
                )
                reduce_lr = ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=8,
                    min_lr=0.00001,
                    verbose=1
                )
                
                history = model.fit(
                    X_train, y_train,
                    epochs=250,
                    batch_size=67,
                    validation_data=(X_test, y_test),
                    callbacks=[early_stopping, reduce_lr],
                    verbose=1
                )
                
                y_pred = model.predict(X_test, verbose=0)
                y_pred_unscaled = target_scaler.inverse_transform(y_pred)
                y_test_unscaled = target_scaler.inverse_transform(y_test.reshape(-1, 1))
                
                mse = mean_squared_error(y_test_unscaled, y_pred_unscaled)
                mae = mean_absolute_error(y_test_unscaled, y_pred_unscaled)
                r2 = r2_score(y_test_unscaled, y_pred_unscaled)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("R² Score", f"{r2:.4f}")
                with col2:
                    st.metric("MSE", f"{mse:.6f}")
                with col3:
                    st.metric("MAE", f"{mae:.4f}")
                
                if r2 < 0:
                    st.warning("Model performance is poor. Consider increasing data, adjusting sequence length, or simplifying features.")
                
            with st.spinner("Generating forecast..."):
                last_sequence = np.hstack([
                    feature_scaler.transform(df_company[feature_columns].drop(columns=[target], errors='ignore').values)[-sequence_length:],
                    target_scaler.transform(df_company[[target]].values)[-sequence_length:]
                ])
                
                forecasts, forecast_dates = generate_forecast(
                    model, 
                    feature_scaler, 
                    target_scaler, 
                    last_sequence, 
                    feature_columns, 
                    target, 
                    forecast_days, 
                    df_company['datetime'].iloc[-1]
                )
                
                # Debug date alignment
                st.write(f"Last historical date: {df_company['datetime'].iloc[-1].date()}")
                st.write(f"Forecast starts from: {forecast_dates[0].date()}")
                
                # Display forecast results
                st.subheader(f"Price Forecast for {selected_company}")
                forecast_df = pd.DataFrame({
                    'Date': forecast_dates,
                    'Predicted Price': forecasts
                })
                
                # Plot forecast with updated historical data
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=df_company['datetime'].tail(20),
                    y=df_company['c'].tail(20),
                    name='Historical',
                    line=dict(color='blue')
                ))
                fig.add_trace(go.Scatter(
                    x=forecast_df['Date'],
                    y=forecast_df['Predicted Price'],
                    name='Forecast',
                    line=dict(color='red', dash='dash')
                ))
                fig.update_layout(
                    title=f'{selected_company} - Price Forecast',
                    xaxis_title='Date',
                    yaxis_title='Price',
                    template='plotly_white'
                )
                st.plotly_chart(fig, use_container_width=True)
                
                st.dataframe(forecast_df, use_container_width=True)
                
                # Display recent historical data for verification
                st.subheader("Recent Historical Data")
                st.dataframe(df_company[['datetime', 'c']].tail(10), use_container_width=True)
                
        except Exception as e:
            st.error(f"Error during forecasting: {e}")
            st.stop()