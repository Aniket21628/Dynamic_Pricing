import pandas as pd
import numpy as np
from datetime import datetime
import os

class DataLoader:
    def __init__(self, data_dir='data/raw'):
        self.data_dir = data_dir
        
    def load_nyc_taxi_data(self, file_path):
        """Load NYC taxi data"""
        df = pd.read_csv(file_path)
        
        # Filter and clean data
        df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])
        df['dropoff_datetime'] = pd.to_datetime(df['dropoff_datetime'])
        
        # Remove invalid entries
        df = df[(df['trip_distance'] > 0) & (df['fare_amount'] > 0)]
        df = df[(df['pickup_latitude'] != 0) & (df['pickup_longitude'] != 0)]
        
        return df
    
    def create_zones(self, df, grid_size=5):
        """Create geographic zones using lat/lon"""
        lat_min, lat_max = df['pickup_latitude'].min(), df['pickup_latitude'].max()
        lon_min, lon_max = df['pickup_longitude'].min(), df['pickup_longitude'].max()
        
        lat_bins = np.linspace(lat_min, lat_max, grid_size + 1)
        lon_bins = np.linspace(lon_min, lon_max, grid_size + 1)
        
        df['pickup_zone'] = pd.cut(df['pickup_latitude'], bins=lat_bins, labels=False, duplicates='drop')
        df['dropoff_zone'] = pd.cut(df['dropoff_longitude'], bins=lon_bins, labels=False, duplicates='drop')
        
        return df, lat_bins, lon_bins
    
    def aggregate_demand(self, df, time_interval_minutes=10):
        """Aggregate demand by time and zones"""
        df['time_slot'] = df['pickup_datetime'].dt.floor(f'{time_interval_minutes}min')
        
        demand = df.groupby(['time_slot', 'pickup_zone', 'dropoff_zone']).size().reset_index(name='demand')
        
        return demand
    
    def extract_features(self, df):
        """Extract features for ML model"""
        features = []
        
        for idx, row in df.iterrows():
            hour = row['pickup_datetime'].hour
            day_of_week = row['pickup_datetime'].dayofweek
            is_weekend = 1 if day_of_week >= 5 else 0
            
            feature_dict = {
                'hour': hour,
                'day_of_week': day_of_week,
                'is_weekend': is_weekend,
                'trip_distance': row['trip_distance'],
                'fare_amount': row['fare_amount'],
                'passenger_count': row['passenger_count'],
                'pickup_zone': row['pickup_zone'],
                'dropoff_zone': row['dropoff_zone']
            }
            features.append(feature_dict)
        
        return pd.DataFrame(features)

# Usage
if __name__ == "__main__":
    loader = DataLoader()
    df = loader.load_nyc_taxi_data('data/raw/yellow_tripdata_2013-03.csv')
    df, lat_bins, lon_bins = loader.create_zones(df, grid_size=10)
    demand = loader.aggregate_demand(df, time_interval_minutes=10)
    features = loader.extract_features(df)
    
    print(f"Loaded {len(df)} trips")
    print(f"Demand shape: {demand.shape}")
    print(f"Features shape: {features.shape}")