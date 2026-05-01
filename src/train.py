import yaml
import os
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from data_processor import ProductionDataProcessor
from sklearn.metrics import accuracy_score, f1_score, classification_report
from onnxmltools.convert.common.data_types import FloatTensorType
import onnxmltools
from data_processor import ProductionDataProcessor
import pickle


CONFIG_PATH = "../configs/train_config.yaml"

class MaintenanceModelTrainer:
    def __init__(self, config_path: str):
        """Initializes the pipeline by loading the YAML configuration."""
        print(f"Loading configuration from {config_path}...")
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
            
        self.model = None
        self.processor = ProductionDataProcessor()

        os.makedirs(self.config['export']['model_save_dir'], exist_ok=True)
        os.makedirs(self.config['export']['onnx_save_dir'], exist_ok=True)
        
        # Ensure output directory exists
        os.makedirs(self.config['export']['output_dir'], exist_ok=True)

    
    def load_and_split_data(self):
        """Reads CSV, applies one-hot encoding, and splits into train/test."""
        
        print("Loading and splitting data...")
        
        data_frame = pd.read_csv(os.path.abspath(self.config['data']['raw_csv_path']))
        
        print("data is loaded successfully")

        data_frame.columns = data_frame.columns.str.replace('[', '', regex=False).str.replace(']', '', regex=False).str.replace('<', '', regex=False)
        # Drop columns that are not features (UDI, Product ID, Failure Type)
        df = data_frame.drop(columns=self.config['data']['columns_to_drop'])
        
        # One-Hot Encode the 'Type' column >>
        df = pd.get_dummies(df, columns=self.config['data']['categorical_columns'], drop_first=True)
        
        # Separate features (X) and target (y)
        target_col = self.config['data']['target_column']
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # Train/Test Split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, 
            test_size=self.config['training']['split_size'], 
            stratify=y,
            random_state=self.config['training']['random_state']
        )
        
        # Identify numerical columns for the processor (everything except the new dummy columns)
        self.numerical_cols = [col for col in X.columns if not col.startswith('Type_')]


    def preprocess_and_balance(self):

        """Scales the data and applies SMOTE to the training set only."""

        from imblearn.over_sampling import RandomOverSampler, SMOTE


        print("Pre-processing and balancing data...")
        
        self.X_train = self.processor.preprocess_for_training(self.X_train, self.numerical_cols)
        
        self.X_test = self.processor.preprocess_for_inference(self.X_test, self.numerical_cols)
        
        smote = SMOTE(
            sampling_strategy=self.config['training']['smote_strategy'], 
            random_state=self.config['training']['random_state']
        )
        self.X_train_balanced, self.y_train_balanced = smote.fit_resample(self.X_train, self.y_train)
        print(f"Balanced training failures: {sum(self.y_train_balanced == 1)}")


    def train_and_evaluate(self):
        """Train and evaluate the model."""
        print("Training model...")
        
        self.model = XGBClassifier(
            random_state=self.config['training']['random_state'])
        

        self.model.fit(self.X_train_balanced.values, self.y_train_balanced)
        
        print("Evaluating model...")
        
        predictions = self.model.predict(self.X_test.values)
        
        print("\n--- Model Evaluation ---")
        print(f"Accuracy: {accuracy_score(self.y_test, predictions):.4f}")
        print(f"F1-Score: {f1_score(self.y_test, predictions):.4f}")
        print(classification_report(self.y_test, predictions))

    def export_artifacts(self):
        """Saves the data processor, the Pickle model, and the ONNX model."""
        print("Exporting production artifacts...")
        
        model_dir = self.config['export']['model_save_dir']
        onnx_dir = self.config['export']['onnx_save_dir']
        
        # for the API
        processor_path = os.path.join(model_dir, "data_processor.pkl")
        self.processor.save_processor(processor_path)
        
        # Save the XGBoost Pickle Model
        pkl_path = os.path.join(model_dir, 
                                self.config['export']['pickle_filename'])
        
        with open(pkl_path, 'wb') as f:
            pickle.dump(self.model, f)
            
        # Convert and save the ONNX Model
        onnx_path = os.path.join(onnx_dir, 
                                 self.config['export']['onnx_filename'])
        
        num_features = self.X_train_balanced.shape[1]

        initial_type = [('float_input', FloatTensorType([None, num_features]))]
        
        print("Converting model to ONNX...")

        onnx_model = onnxmltools.convert_xgboost(self.model, initial_types=initial_type)
        
        print("Converting model to ONNX is done, saving ONNX model...")
        with open(onnx_path, "wb") as f:
            f.write(onnx_model.SerializeToString())
            
        print(f"Success! Artifacts saved to {model_dir} and {onnx_dir}")


if __name__ == "__main__":

    trainer = MaintenanceModelTrainer(config_path=CONFIG_PATH)
    
    
    trainer.load_and_split_data()
    trainer.preprocess_and_balance()
    trainer.train_and_evaluate()
    trainer.export_artifacts()