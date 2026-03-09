import os 
import torch 
import torch .nn as nn 
import torch .optim as optim 
from torch .utils .data import DataLoader 
from tqdm import tqdm 
from dataset import MultimodalCropDataset 
from model import HybridYieldPredictor 
def calculate_metrics (predictions ,targets ):
    """
    Computes common regression metrics for crop yield.
    """
    mae =torch .mean (torch .abs (predictions -targets ))
    mse =torch .mean ((predictions -targets )**2 )
    rmse =torch .sqrt (mse )
    mape =torch .mean (torch .abs ((targets -predictions )/targets ))*100 
    target_mean =torch .mean (targets )
    ss_tot =torch .sum ((targets -target_mean )**2 )
    ss_res =torch .sum ((targets -predictions )**2 )
    r2 =1 -(ss_res /ss_tot )if ss_tot !=0 else torch .zeros_like (ss_res )
    accuracy =max (0.0 ,100.0 -mape .item ())
    return {
    'MAE':mae .item (),
    'RMSE':rmse .item (),
    'MAPE':mape .item (),
    'R2':r2 .item (),
    'Accuracy':accuracy 
    }
def train_model (data_dir ,num_epochs =10 ,batch_size =32 ,learning_rate =0.001 ):
    device =torch .device ('cuda'if torch .cuda .is_available ()else 'cpu')
    print (f"Using device: {device}")
    print ("Loading datasets...")
    train_dataset =MultimodalCropDataset (data_dir ,split ='train')
    val_dataset =MultimodalCropDataset (data_dir ,split ='val')
    from sklearn .preprocessing import StandardScaler 
    import joblib 
    print ("Normalizing numerical features...")
    scaler =StandardScaler ()
    train_dataset .tabular_features [:,1 :]=scaler .fit_transform (train_dataset .tabular_features [:,1 :])
    val_dataset .tabular_features [:,1 :]=scaler .transform (val_dataset .tabular_features [:,1 :])
    train_loader =DataLoader (train_dataset ,batch_size =batch_size ,shuffle =True )
    val_loader =DataLoader (val_dataset ,batch_size =batch_size ,shuffle =False )
    model =HybridYieldPredictor ().to (device )
    criterion =nn .MSELoss ()
    optimizer =optim .Adam (model .parameters (),lr =learning_rate )
    print (f"Starting training for {num_epochs} epochs...")
    for epoch in range (num_epochs ):
        model .train ()
        train_loss =0.0 
        progress_bar =tqdm (train_loader ,desc =f"Epoch {epoch+1}/{num_epochs} [Train]")
        for batch in progress_bar :
            spatial =batch ['spatial'].to (device )
            temporal =batch ['temporal'].to (device )
            tabular =batch ['tabular'].to (device )
            targets =batch ['target'].to (device )
            predictions =model (spatial ,temporal ,tabular )
            loss =criterion (predictions ,targets )
            optimizer .zero_grad ()
            loss .backward ()
            optimizer .step ()
            train_loss +=loss .item ()*targets .size (0 )
            progress_bar .set_postfix ({'loss':loss .item ()})
        train_loss /=len (train_loader .dataset )
        model .eval ()
        val_loss =0.0 
        all_preds =[]
        all_targets =[]
        with torch .no_grad ():
            for batch in tqdm (val_loader ,desc =f"Epoch {epoch+1}/{num_epochs} [Val]"):
                spatial =batch ['spatial'].to (device )
                temporal =batch ['temporal'].to (device )
                tabular =batch ['tabular'].to (device )
                targets =batch ['target'].to (device )
                predictions =model (spatial ,temporal ,tabular )
                loss =criterion (predictions ,targets )
                val_loss +=loss .item ()*targets .size (0 )
                all_preds .append (predictions )
                all_targets .append (targets )
        val_loss /=len (val_loader .dataset )
        all_preds =torch .cat (all_preds )
        all_targets =torch .cat (all_targets )
        metrics =calculate_metrics (all_preds ,all_targets )
        print (f"Epoch [{epoch+1}/{num_epochs}] - Train Loss (MSE): {train_loss:.4f} | Val Loss (MSE): {val_loss:.4f}")
        print (f"Validation Metrics -> MAE: {metrics['MAE']:.3f}, RMSE: {metrics['RMSE']:.3f}, MAPE: {metrics['MAPE']:.2f}%, Accuracy: {metrics['Accuracy']:.2f}%, R2: {metrics['R2']:.4f}\n")
    os .makedirs ('checkpoints',exist_ok =True )
    torch .save (model .state_dict (),'checkpoints/hybrid_crop_model.pth')
    joblib .dump (scaler ,'checkpoints/scaler.pkl')
    print ("Training complete. Model and Scaler saved to checkpoints/")
if __name__ =="__main__":
    base_data_dir =os .path .join (os .path .dirname (__file__ ),'data')
    train_model (data_dir =base_data_dir ,num_epochs =5 ,batch_size =16 )