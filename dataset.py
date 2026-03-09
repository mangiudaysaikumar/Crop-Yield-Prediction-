import os 
import torch 
import numpy as np 
import pandas as pd 
from torch .utils .data import Dataset ,DataLoader 
class MultimodalCropDataset (Dataset ):
    """
    A PyTorch Dataset that loads spatial, temporal, and tabular data for crop yield prediction.
    """
    def __init__ (self ,data_dir ,split ='train'):
        super ().__init__ ()
        self .data_dir =data_dir 
        self .split =split 
        self .metadata_path =os .path .join (data_dir ,f'{split}_metadata.csv')
        if not os .path .exists (self .metadata_path ):
            raise FileNotFoundError (f"Metadata file not found: {self.metadata_path}. Please run prepare_real_dataset.py first.")
        self .metadata =pd .read_csv (self .metadata_path )
        feature_cols =['crop_type','historical_avg_yield','fertilizer_amount','soil_ph','solar_radiation_index','cumulative_precipitation','gdd','drought_index']
        self .tabular_features =self .metadata [feature_cols ].values 
        self .targets =self .metadata ['target_yield'].values 
        self .spatial_dir =os .path .join (data_dir ,f'{split}_spatial')
        self .temporal_dir =os .path .join (data_dir ,f'{split}_temporal')
    def __len__ (self ):
        return len (self .metadata )
    def __getitem__ (self ,idx ):
        tab_data =torch .tensor (self .tabular_features [idx ],dtype =torch .float32 )
        spatial_path =os .path .join (self .spatial_dir ,f'spatial_{idx}.pt')
        spatial_data =torch .load (spatial_path )
        temporal_path =os .path .join (self .temporal_dir ,f'temporal_{idx}.pt')
        temporal_data =torch .load (temporal_path )
        target =torch .tensor (self .targets [idx ],dtype =torch .float32 )
        return {
        'spatial':spatial_data ,
        'temporal':temporal_data ,
        'tabular':tab_data ,
        'target':target 
        }