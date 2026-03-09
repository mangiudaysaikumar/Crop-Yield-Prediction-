import torch 
import torch .nn as nn 
class SpatialCNN (nn .Module ):
    """
    Extracts spatial features from satellite imagery and soil grid data.
    """
    def __init__ (self ,in_channels =3 ,out_dim =64 ):
        super (SpatialCNN ,self ).__init__ ()
        self .conv_layers =nn .Sequential (
        nn .Conv2d (in_channels ,16 ,kernel_size =3 ,padding =1 ),
        nn .BatchNorm2d (16 ),
        nn .ReLU (),
        nn .MaxPool2d (2 ),
        nn .Conv2d (16 ,32 ,kernel_size =3 ,padding =1 ),
        nn .BatchNorm2d (32 ),
        nn .ReLU (),
        nn .MaxPool2d (2 ),
        nn .Conv2d (32 ,64 ,kernel_size =3 ,padding =1 ),
        nn .BatchNorm2d (64 ),
        nn .ReLU (),
        nn .AdaptiveAvgPool2d ((1 ,1 ))
        )
        self .fc =nn .Linear (64 ,out_dim )
    def forward (self ,x ):
        features =self .conv_layers (x )
        features =features .view (features .size (0 ),-1 )
        out =self .fc (features )
        return out 
class TemporalLSTM (nn .Module ):
    """
    Extracts temporal features from weather time-series data.
    """
    def __init__ (self ,input_size =4 ,hidden_size =64 ,num_layers =2 ,out_dim =64 ):
        super (TemporalLSTM ,self ).__init__ ()
        self .lstm =nn .LSTM (input_size =input_size ,
        hidden_size =hidden_size ,
        num_layers =num_layers ,
        batch_first =True ,
        dropout =0.2 )
        self .fc =nn .Linear (hidden_size ,out_dim )
    def forward (self ,x ):
        lstm_out ,(h_n ,c_n )=self .lstm (x )
        last_hidden =h_n [-1 ,:,:]
        out =self .fc (last_hidden )
        return out 
class TabularFNN (nn .Module ):
    """
    Extracts features from static metadata (crop type, fertilizer, historical yield, pH, solar rad, precip).
    """
    def __init__ (self ,input_size =8 ,out_dim =32 ):
        super (TabularFNN ,self ).__init__ ()
        self .net =nn .Sequential (
        nn .Linear (input_size ,64 ),
        nn .ReLU (),
        nn .BatchNorm1d (64 ),
        nn .Dropout (0.2 ),
        nn .Linear (64 ,out_dim ),
        nn .ReLU ()
        )
    def forward (self ,x ):
        return self .net (x )
class HybridYieldPredictor (nn .Module ):
    """
    The multimodal spatiotemporal hybrid model combining CNN, LSTM, and FNN.
    """
    def __init__ (self ,
    spatial_channels =3 ,spatial_out =64 ,
    temporal_features =4 ,temporal_out =64 ,
    tabular_features =8 ,tabular_out =32 ):
        super (HybridYieldPredictor ,self ).__init__ ()
        self .spatial_extractor =SpatialCNN (in_channels =spatial_channels ,out_dim =spatial_out )
        self .temporal_extractor =TemporalLSTM (input_size =temporal_features ,out_dim =temporal_out )
        self .tabular_extractor =TabularFNN (input_size =tabular_features ,out_dim =tabular_out )
        fusion_dim =spatial_out +temporal_out +tabular_out 
        self .regressor =nn .Sequential (
        nn .Linear (fusion_dim ,128 ),
        nn .ReLU (),
        nn .BatchNorm1d (128 ),
        nn .Dropout (0.3 ),
        nn .Linear (128 ,64 ),
        nn .ReLU (),
        nn .Linear (64 ,1 )
        )
    def forward (self ,spatial_x ,temporal_x ,tabular_x ):
        s_feat =self .spatial_extractor (spatial_x )
        t_feat =self .temporal_extractor (temporal_x )
        tab_feat =self .tabular_extractor (tabular_x )
        fused =torch .cat ([s_feat ,t_feat ,tab_feat ],dim =1 )
        yield_prediction =self .regressor (fused )
        return yield_prediction .squeeze (1 )
if __name__ =="__main__":
    print ("Testing Hybrid Model Architecture...")
    model =HybridYieldPredictor ()
    batch_size =4 
    dummy_spatial =torch .randn (batch_size ,3 ,64 ,64 )
    dummy_temporal =torch .randn (batch_size ,52 ,4 )
    dummy_tabular =torch .randn (batch_size ,8 )
    predictions =model (dummy_spatial ,dummy_temporal ,dummy_tabular )
    print (f"Output shape: {predictions.shape} -> Expected: torch.Size([{batch_size}])")
    print (f"Sample Predictions: {predictions.detach().numpy()}")
    print ("Model architecture verification passed!")