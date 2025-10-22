# Coffee Sales Analysis - Complete Implementation
# Dataset: Coffee vending machine sales data (March 2024 - July 2024)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from datetime import datetime
from scipy.stats import zscore
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')

class CoffeeSalesAnalyzer:
    def __init__(self, csv_file_path):
        """Initialize the analyzer with the dataset path"""
        self.csv_file_path = csv_file_path
        self.data = None
        self.cleaned_data = None
        self.models = {}
        
    def load_data(self):
        """Load and display basic information about the dataset"""
        try:
            self.data = pd.read_csv(self.csv_file_path)
            print("✅ Data loaded successfully!")
            print(f"Dataset shape: {self.data.shape}")
            print("\n📊 First 5 rows:")
            print(self.data.head())
            print("\n📈 Dataset info:")
            print(self.data.info())
            return self.data
        except FileNotFoundError:
            print("❌ File not found. Please check the file path.")
            return None
    
    def data_cleaning(self):
        """Clean and preprocess the data"""
        if self.data is None:
            print("❌ Please load data first!")
            return None
            
        print("\n🧹 Starting data cleaning...")
        self.cleaned_data = self.data.copy()
        
        # Check for missing values
        print("\n🔍 Missing values:")
        print(self.cleaned_data.isnull().sum())
        
        # Handle missing values in 'card' column (cash payments don't have card info)
        self.cleaned_data['card'].fillna('CASH_PAYMENT', inplace=True)
        
        # Convert date columns to datetime
        self.cleaned_data['date'] = pd.to_datetime(self.cleaned_data['date'])
        self.cleaned_data['datetime'] = pd.to_datetime(self.cleaned_data['datetime'])
        
        # Feature engineering
        self.cleaned_data['month'] = self.cleaned_data['date'].dt.strftime('%Y-%m')
        self.cleaned_data['day_of_week'] = self.cleaned_data['date'].dt.day_name()
        self.cleaned_data['weekday_num'] = self.cleaned_data['date'].dt.dayofweek
        self.cleaned_data['hour'] = self.cleaned_data['datetime'].dt.hour
        self.cleaned_data['day_of_month'] = self.cleaned_data['date'].dt.day
        self.cleaned_data['is_weekend'] = self.cleaned_data['weekday_num'].isin([5, 6]).astype(int)
        
        # Create time periods
        def categorize_time(hour):
            if 6 <= hour < 12:
                return 'Morning'
            elif 12 <= hour < 17:
                return 'Afternoon'
            elif 17 <= hour < 21:
                return 'Evening'
            else:
                return 'Night'
        
        self.cleaned_data['time_period'] = self.cleaned_data['hour'].apply(categorize_time)
        
        # Remove outliers using IQR method
        Q1 = self.cleaned_data['money'].quantile(0.25)
        Q3 = self.cleaned_data['money'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers_before = len(self.cleaned_data)
        self.cleaned_data = self.cleaned_data[
            (self.cleaned_data['money'] >= lower_bound) & 
            (self.cleaned_data['money'] <= upper_bound)
        ]
        outliers_removed = outliers_before - len(self.cleaned_data)
        
        print(f"✅ Data cleaning completed!")
        print(f"📉 Outliers removed: {outliers_removed}")
        print(f"📊 Final dataset shape: {self.cleaned_data.shape}")
        
        return self.cleaned_data
    
    def exploratory_data_analysis(self):
        """Perform comprehensive EDA"""
        if self.cleaned_data is None:
            print("❌ Please clean data first!")
            return
            
        print("\n📊 EXPLORATORY DATA ANALYSIS")
        print("=" * 50)
        
        # Basic statistics
        print("\n💰 Revenue Statistics:")
        print(self.cleaned_data['money'].describe())
        
        # Coffee sales summary
        coffee_stats = self.cleaned_data.groupby('coffee_name').agg({
            'money': ['sum', 'mean', 'count']
        }).round(2)
        coffee_stats.columns = ['Total_Revenue', 'Avg_Price', 'Total_Sales']
        coffee_stats = coffee_stats.sort_values('Total_Revenue', ascending=False)
        print("\n☕ Coffee Sales Summary:")
        print(coffee_stats)
        
        # Payment method analysis
        payment_stats = self.cleaned_data['cash_type'].value_counts(normalize=True) * 100
        print(f"\n💳 Payment Methods:")
        for method, percentage in payment_stats.items():
            print(f"{method}: {percentage:.1f}%")
        
        self._create_visualizations()
    
    def _create_visualizations(self):
        """Create comprehensive visualizations"""
        
        # Set up the plotting style
        plt.rcParams['figure.figsize'] = (15, 10)
        
        # 1. Revenue by Coffee Type
        fig, axes = plt.subplots(2, 2, figsize=(20, 15))
        
        # Revenue by coffee type
        revenue_by_coffee = self.cleaned_data.groupby('coffee_name')['money'].sum().sort_values(ascending=False)
        axes[0, 0].bar(range(len(revenue_by_coffee)), revenue_by_coffee.values, color='steelblue')
        axes[0, 0].set_title('Total Revenue by Coffee Type', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Coffee Type')
        axes[0, 0].set_ylabel('Revenue')
        axes[0, 0].set_xticks(range(len(revenue_by_coffee)))
        axes[0, 0].set_xticklabels(revenue_by_coffee.index, rotation=45, ha='right')
        
        # Sales count by coffee type
        sales_by_coffee = self.cleaned_data['coffee_name'].value_counts()
        axes[0, 1].bar(range(len(sales_by_coffee)), sales_by_coffee.values, color='lightcoral')
        axes[0, 1].set_title('Sales Count by Coffee Type', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Coffee Type')
        axes[0, 1].set_ylabel('Number of Sales')
        axes[0, 1].set_xticks(range(len(sales_by_coffee)))
        axes[0, 1].set_xticklabels(sales_by_coffee.index, rotation=45, ha='right')
        
        # Daily sales trend
        daily_sales = self.cleaned_data.groupby('date')['money'].sum()
        axes[1, 0].plot(daily_sales.index, daily_sales.values, marker='o', linewidth=2)
        axes[1, 0].set_title('Daily Sales Trend', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Date')
        axes[1, 0].set_ylabel('Daily Revenue')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Hourly sales pattern
        hourly_sales = self.cleaned_data.groupby('hour')['money'].sum()
        axes[1, 1].bar(hourly_sales.index, hourly_sales.values, color='green', alpha=0.7)
        axes[1, 1].set_title('Hourly Sales Pattern', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Hour of Day')
        axes[1, 1].set_ylabel('Revenue')
        
        plt.tight_layout()
        plt.show()
        
        # Additional visualizations
        self._create_advanced_visualizations()
    
    def _create_advanced_visualizations(self):
        """Create advanced visualizations"""
        
        # Weekly pattern analysis
        fig, axes = plt.subplots(2, 2, figsize=(20, 12))
        
        # Day of week analysis
        weekly_sales = self.cleaned_data.groupby('day_of_week')['money'].sum()
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        weekly_sales = weekly_sales.reindex(day_order)
        
        axes[0, 0].bar(range(len(weekly_sales)), weekly_sales.values, color='purple', alpha=0.7)
        axes[0, 0].set_title('Weekly Sales Pattern', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Day of Week')
        axes[0, 0].set_ylabel('Revenue')
        axes[0, 0].set_xticks(range(len(weekly_sales)))
        axes[0, 0].set_xticklabels(weekly_sales.index, rotation=45)
        
        # Monthly trend
        monthly_sales = self.cleaned_data.groupby('month')['money'].sum()
        axes[0, 1].plot(range(len(monthly_sales)), monthly_sales.values, marker='o', linewidth=3, color='red')
        axes[0, 1].set_title('Monthly Sales Trend', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Month')
        axes[0, 1].set_ylabel('Revenue')
        axes[0, 1].set_xticks(range(len(monthly_sales)))
        axes[0, 1].set_xticklabels(monthly_sales.index, rotation=45)
        
        # Payment method distribution
        payment_dist = self.cleaned_data['cash_type'].value_counts()
        axes[1, 0].pie(payment_dist.values, labels=payment_dist.index, autopct='%1.1f%%', startangle=90)
        axes[1, 0].set_title('Payment Method Distribution', fontsize=14, fontweight='bold')
        
        # Time period analysis
        time_period_sales = self.cleaned_data.groupby('time_period')['money'].sum()
        axes[1, 1].bar(time_period_sales.index, time_period_sales.values, color=['orange', 'blue', 'green', 'red'])
        axes[1, 1].set_title('Sales by Time Period', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Time Period')
        axes[1, 1].set_ylabel('Revenue')
        
        plt.tight_layout()
        plt.show()
        
        # Heatmap of sales by hour and day
        pivot_data = self.cleaned_data.groupby(['day_of_week', 'hour'])['money'].sum().unstack()
        pivot_data = pivot_data.reindex(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'])
        
        plt.figure(figsize=(15, 8))
        sns.heatmap(pivot_data, annot=True, fmt='.0f', cmap='YlOrRd', cbar_kws={'label': 'Revenue'})
        plt.title('Sales Heatmap: Day of Week vs Hour', fontsize=16, fontweight='bold')
        plt.xlabel('Hour of Day')
        plt.ylabel('Day of Week')
        plt.tight_layout()
        plt.show()
    
    def prepare_ml_data(self):
        """Prepare data for machine learning"""
        if self.cleaned_data is None:
            print("❌ Please clean data first!")
            return None
            
        print("\n🤖 Preparing data for Machine Learning...")
        
        # Create features for modeling
        ml_data = self.cleaned_data.copy()
        
        # Encode categorical variables
        le_coffee = LabelEncoder()
        le_cash_type = LabelEncoder()
        le_time_period = LabelEncoder()
        
        ml_data['coffee_name_encoded'] = le_coffee.fit_transform(ml_data['coffee_name'])
        ml_data['cash_type_encoded'] = le_cash_type.fit_transform(ml_data['cash_type'])
        ml_data['time_period_encoded'] = le_time_period.fit_transform(ml_data['time_period'])
        
        # Select features for modeling
        features = [
            'coffee_name_encoded', 'cash_type_encoded', 'hour', 
            'weekday_num', 'day_of_month', 'is_weekend', 'time_period_encoded'
        ]
        
        X = ml_data[features]
        y = ml_data['money']
        
        return X, y, ml_data
    
    def train_models(self):
        """Train multiple ML models to predict sales"""
        X, y, ml_data = self.prepare_ml_data()
        
        if X is None:
            return
            
        print("\n🎯 Training Machine Learning Models...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train Linear Regression
        lr_model = LinearRegression()
        lr_model.fit(X_train, y_train)
        lr_pred = lr_model.predict(X_test)
        
        # Train Random Forest
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(X_train, y_train)
        rf_pred = rf_model.predict(X_test)
        
        # Store models
        self.models['linear_regression'] = lr_model
        self.models['random_forest'] = rf_model
        
        # Evaluate models
        print("\n📊 Model Performance:")
        print("="*50)
        
        print("\n🔵 Linear Regression:")
        lr_mse = mean_squared_error(y_test, lr_pred)
        lr_r2 = r2_score(y_test, lr_pred)
        lr_mae = mean_absolute_error(y_test, lr_pred)
        print(f"MSE: {lr_mse:.2f}")
        print(f"R²: {lr_r2:.3f}")
        print(f"MAE: {lr_mae:.2f}")
        
        print("\n🌳 Random Forest:")
        rf_mse = mean_squared_error(y_test, rf_pred)
        rf_r2 = r2_score(y_test, rf_pred)
        rf_mae = mean_absolute_error(y_test, rf_pred)
        print(f"MSE: {rf_mse:.2f}")
        print(f"R²: {rf_r2:.3f}")
        print(f"MAE: {rf_mae:.2f}")
        
        # Feature importance for Random Forest
        feature_names = X.columns
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n🎯 Feature Importance (Random Forest):")
        print(importance_df)
        
        # Plot feature importance
        plt.figure(figsize=(10, 6))
        plt.bar(importance_df['feature'], importance_df['importance'])
        plt.title('Feature Importance - Random Forest Model', fontsize=14, fontweight='bold')
        plt.xlabel('Features')
        plt.ylabel('Importance')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
        
        return self.models
    
    def generate_insights(self):
        """Generate business insights from the analysis"""
        if self.cleaned_data is None:
            print("❌ Please clean data first!")
            return
            
        print("\n💡 BUSINESS INSIGHTS & RECOMMENDATIONS")
        print("="*60)
        
        # Top performing products
        top_products = self.cleaned_data.groupby('coffee_name')['money'].sum().sort_values(ascending=False)
        print(f"\n🏆 Top Revenue Generator: {top_products.index[0]} (${top_products.iloc[0]:.2f})")
        
        # Peak hours
        peak_hours = self.cleaned_data.groupby('hour')['money'].sum().sort_values(ascending=False).head(3)
        print(f"\n⏰ Peak Sales Hours: {', '.join([f'{h}:00' for h in peak_hours.index])}")
        
        # Best performing days
        best_days = self.cleaned_data.groupby('day_of_week')['money'].sum().sort_values(ascending=False).head(3)
        print(f"\n📅 Best Performing Days: {', '.join(best_days.index)}")
        
        # Payment preferences
        payment_pref = self.cleaned_data['cash_type'].value_counts(normalize=True) * 100
        print(f"\n💳 Payment Preference: {payment_pref.index[0]} ({payment_pref.iloc[0]:.1f}%)")
        
        # Average transaction value
        avg_transaction = self.cleaned_data['money'].mean()
        print(f"\n💰 Average Transaction Value: ${avg_transaction:.2f}")
        
        # Recommendations
        print("\n🎯 STRATEGIC RECOMMENDATIONS:")
        print("-" * 40)
        print("1. 📈 Focus marketing efforts on top-performing products")
        print("2. ⏰ Ensure adequate staffing during peak hours (10 AM, 7 PM)")
        print("3. 🗓️  Plan special promotions for high-traffic days")
        print("4. 💳 Optimize payment systems based on customer preferences")
        print("5. 📊 Use predictive models for inventory management")
        print("6. 🎯 Target afternoon customers with specific coffee varieties")
    
    def run_complete_analysis(self):
        """Run the complete analysis pipeline"""
        print("🚀 Starting Complete Coffee Sales Analysis...")
        print("="*60)
        
        # Load data
        if self.load_data() is None:
            return
            
        # Clean data
        if self.data_cleaning() is None:
            return
            
        # Perform EDA
        self.exploratory_data_analysis()
        
        # Train ML models
        self.train_models()
        
        # Generate insights
        self.generate_insights()
        
        print("\n✅ Analysis Complete! Check the visualizations and insights above.")

# Example usage
if __name__ == "__main__":
    # Initialize the analyzer
    analyzer = CoffeeSalesAnalyzer('coffee_sales.csv')
    
    # Run complete analysis
    analyzer.run_complete_analysis()
    
    # For individual components, you can also use:
    # analyzer.load_data()
    # analyzer.data_cleaning()
    # analyzer.exploratory_data_analysis()
    # analyzer.train_models()
    # analyzer.generate_insights()