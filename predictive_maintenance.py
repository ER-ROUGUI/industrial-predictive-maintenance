import os
import yaml
import pickle
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# ONNX specific libraries
from onnxmltools.convert import convert_xgboost
from onnxconverter_common.data_types import FloatTensorType

# Global variables
DATA_DIR=os.path.abspath("datasets")
MODEL_DIR=os.path.abspath("models")
ONNX_DIR=os.path.abspath("onnx_models")
DATA_ZIP_PATH=os.path.join(DATA_DIR, "predictive_maintenance_data.zip")
MODEL_SAVE_PATH=os.path.join(MODEL_DIR, "predictive_maintenance_model.pkl")
MODEL_ONNX_SAVE_PATH=os.path.join(ONNX_DIR, "predictive_maintenance_model.onnx")

SPLIT_RATIO=0.2
RANDOM_STATE=42



class data_doctor:

    def __init__(self, data_path):
        self.data_path = data_path

    def extract_zip(self, zip_dir):

        """Unzip data or zip it"""
        import zipfile

        with zipfile.ZipFile(DATA_ZIP_PATH, 'r') as zip_ref:

            zip_ref.extractall(DATA_DIR)

    # def load_data(self, data_path):
    #     data = pd.read_csv(data_path)
    #     return data

    def convert_to_onnx(self, model):

        import onnxmltools
        from skl2onnx.common.data_types import FloatTensorType

        num_features = X_train_scaled.shape[1]
        initial_type = [('float_input', FloatTensorType([None, num_features]))]

        onnx_model = onnxmltools.convert_xgboost(model, initial_types=initial_type)

        return onnx_model


    def save_at(self, dir_to_save, models:list, save_model=True):

        """save model ; if save_model is False we save the ONNX"""
        import pickle
        os.makedirs(dir_to_save, exist_ok=True)
        models_name = [f"{i}.pkl" for i in models]
        if save_model:
            for model, model_name in zip(models, models_name):
                with open(os.path.join(dir_to_save, model_name), "wb") as f:
                    pickle.dump(model, f)
                print(f"Model saved at {os.path.join(dir_to_save, model_name)}")

        else:

            for model, model_name in zip(models, models_name):
                onnx_filename = model_name.replace(".pkl", ".onnx")
                full_path_onnx = os.path.join(dir_to_save, onnx_filename)
            
                with open(full_path_onnx, "wb") as f:
                    f.write(self.convert_to_onnx(model).SerializeToString())

            print(f"Success! Model exported as {onnx_filename} in {full_path_onnx}")




    

    def skim_data(self):
        pass

    def process_data(self):
        pass

    def visualize_data(self):
        """Here we will visualize the data using matplotlib or seaborn 
        to understand the distribution of the features and the target variable."""

        import matplotlib.pyplot as plt

        pass



        

class PredictiveMaintenance:
    pass



if __name__ == "__main__":
    pass