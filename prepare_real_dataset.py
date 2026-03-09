import os 
import torch 
import numpy as np 
import pandas as pd 
from tqdm import tqdm 
def process_real_dataset (csv_path ,output_dir ,max_samples =2500 ,split_ratio =0.8 ):
    print (f"Loading real dataset from {csv_path}...")
    df =pd .read_csv (csv_path )
    df =df .sample (n =min (len (df ),max_samples ),random_state =42 ).reset_index (drop =True )
    crop_means =df .groupby ('crop')['yield_tons_per_hectare'].mean ().to_dict ()
    train_size =int (len (df )*split_ratio )
    train_df =df .iloc [:train_size ].copy ()
    val_df =df .iloc [train_size :].copy ()
    def extract_and_save (split_df ,split_name ):
        print (f"Processing {split_name} split ({len(split_df)} samples)...")
        spatial_dir =os .path .join (output_dir ,f'{split_name}_spatial')
        temporal_dir =os .path .join (output_dir ,f'{split_name}_temporal')
        os .makedirs (spatial_dir ,exist_ok =True )
        os .makedirs (temporal_dir ,exist_ok =True )
        metadata_list =[]
        for i ,(_ ,row )in enumerate (tqdm (split_df .iterrows (),total =len (split_df ))):
            crop_type =0 if row ['crop'].lower ().strip ()=='maize'else 1 
            hist_yield =crop_means .get (row ['crop'],10.0 )
            fertilizer =row ['fertilizer_kg_per_ha']
            soil_ph =row ['soil_ph']
            solar_rad =row ['solar_radiation']
            precip =row ['rainfall_mm']
            gdd =((row ['max_temp_c']+row ['min_temp_c'])/2 )*120 
            drought_index =max (0.0 ,1.0 -(precip /500.0 ))
            target_yield =row ['yield_tons_per_hectare']
            metadata_list .append ({
            'sample_id':i ,
            'crop_type':crop_type ,
            'historical_avg_yield':hist_yield ,
            'fertilizer_amount':fertilizer ,
            'soil_ph':soil_ph ,
            'solar_radiation_index':solar_rad ,
            'cumulative_precipitation':precip ,
            'gdd':gdd ,
            'drought_index':drought_index ,
            'target_yield':target_yield 
            })
            grid_size =64 
            x =np .linspace (-1 ,1 ,grid_size )
            y =np .linspace (-1 ,1 ,grid_size )
            X ,Y =np .meshgrid (x ,y )
            val_ndvi =float (row ['ndvi'])
            val_moist =float (row ['soil_moisture'])
            val_elev =float (row ['elevation_m'])
            ch1_ndvi =val_ndvi +(np .sin (X *3 )*np .cos (Y *3 ))*0.1 
            ch2_moist =val_moist +(X +Y )*5.0 
            ch3_elev =val_elev +(X **2 +Y **2 )*10.0 
            spatial_tensor =torch .tensor (np .stack ([ch1_ndvi ,ch2_moist ,ch3_elev ]),dtype =torch .float32 )
            torch .save (spatial_tensor ,os .path .join (spatial_dir ,f'spatial_{i}.pt'))
            weeks =np .arange (52 )
            temp_curve =row ['avg_temp_c']+np .sin (weeks *(2 *np .pi /52 ))*(row ['max_temp_c']-row ['min_temp_c'])/2 
            rain_curve =np .random .exponential (scale =row ['rainfall_mm']/52.0 ,size =52 )
            humid_curve =np .clip (row ['humidity_percent']+(rain_curve -np .mean (rain_curve ))*2 ,0 ,100 )
            wind_curve =row ['wind_speed_mps']+np .random .normal (0 ,0.5 ,size =52 )
            temporal_tensor =torch .tensor (np .stack ([temp_curve ,rain_curve ,humid_curve ,wind_curve ],axis =1 ),dtype =torch .float32 )
            torch .save (temporal_tensor ,os .path .join (temporal_dir ,f'temporal_{i}.pt'))
        pd .DataFrame (metadata_list ).to_csv (os .path .join (output_dir ,f'{split_name}_metadata.csv'),index =False )
        print (f"Finished writing {split_name} split.")
    extract_and_save (train_df ,'train')
    extract_and_save (val_df ,'val')
if __name__ =='__main__':
    base_data_dir =os .path .join (os .path .dirname (__file__ ),'data')
    csv_file ='/Users/siddhu/Projects/AntiGravity/Crop Yield Prediction MiniProject/crop_yield_prediction_dataset.csv'
    process_real_dataset (csv_file ,base_data_dir ,max_samples =3000 ,split_ratio =0.8 )