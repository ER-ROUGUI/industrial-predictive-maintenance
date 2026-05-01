import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

class ProductionDataProcessor:
    def __init__(self):

        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy="median") # Fills missing with median
        
        # We will store the upper and lower limits for outliers here
        self.outlier_bounds = {}

    def handle_outliers_train(self, data_frame, numerical_cols):
        """
        Learns the 1st and 99th percentiles of the training data.
        In production, we CLIP (cap) outliers instead of dropping them, 
        so the API never crashes on extreme sensor values.
        """
        for col in numerical_cols:
            lower = data_frame[col].quantile(0.01)
            upper = data_frame[col].quantile(0.99)
            self.outlier_bounds[col] = (lower, upper)
            
            # Cap the extreme values
            data_frame[col] = np.clip(data_frame[col], lower, upper)
        return data_frame

    def handle_outliers_inference(self, data_frame, numerical_cols):
        """
        Applies the previously learned bounds to new, live API data.
        """
        for col in numerical_cols:
            lower, upper = self.outlier_bounds[col]
            data_frame[col] = np.clip(data_frame[col], lower, upper)
        return data_frame

    def preprocess_for_training(self, data_frame, numerical_cols):
        """ """

        for col in numerical_cols:
            if not pd.api.types.is_numeric_dtype(data_frame[col]):
                raise TypeError(f"CRITICAL ERROR: Column '{col}' is in numerical_cols but contains non-numeric data!")
            
        # Learn and fill missing values
        data_frame[numerical_cols] = self.imputer.fit_transform(data_frame[numerical_cols])
        
        data_frame = self.handle_outliers_train(data_frame, numerical_cols)
        
        # Learn scaling weights and transform
        data_frame[numerical_cols] = self.scaler.fit_transform(data_frame[numerical_cols])
        
        return data_frame

    def preprocess_for_inference(self, data_frame, numerical_cols):
        """
        Used ONLY by main.py (FastAPI).
        
        """
        # Fill missing values using the training data's median
        data_frame[numerical_cols] = self.imputer.transform(data_frame[numerical_cols])
        
        # Clip outliers using the training data's bounds
        data_frame = self.handle_outliers_inference(data_frame, numerical_cols)
        
        # Scale using the training data's weights
        data_frame[numerical_cols] = self.scaler.transform(data_frame[numerical_cols])
        
        return data_frame


    def save_processor(self, filepath):
        """Saves the entire state of this class so FastAPI can load it."""
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
            
    @classmethod
    def load_processor(cls, filepath):
        """Loads the saved processor for the API."""
        with open(filepath, 'rb') as f:
            return pickle.load(f)