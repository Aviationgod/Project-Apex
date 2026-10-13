import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

# --- 1. ARCHITECTURE ---
class RacelineSeq2SeqDilated(nn.Module):
    def __init__(self, in_channels, seq_len):
        super(RacelineSeq2SeqDilated, self).__init__()
        self.conv_block = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2, dilation=1),
            nn.BatchNorm1d(32), nn.GELU(), nn.Dropout(0.2),
            nn.Conv1d(32, 64, kernel_size=5, padding=4, dilation=2),
            nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(0.2),
            nn.Conv1d(64, 64, kernel_size=5, padding=8, dilation=4),
            nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(0.2),
            nn.Conv1d(64, 32, kernel_size=5, padding=16, dilation=8),
            nn.BatchNorm1d(32), nn.GELU(), nn.Dropout(0.2),
            nn.Conv1d(32, 1, kernel_size=5, padding=2, dilation=1)
        )
    def forward(self, x):
        return self.conv_block(x.permute(0, 2, 1)).squeeze(1)

# --- 2. SEQUENCE GENERATOR ---
def create_seq2seq_data(df, features, target_col, seq_length=140):
    xs, ys = [], []
    for track in df['track_name'].unique():
        track_df = df[df['track_name'] == track]
        feat_data = track_df[features].values
        targ_data = track_df[target_col].values
        for i in range(len(feat_data) - seq_length):
            xs.append(feat_data[i:i + seq_length])
            ys.append(targ_data[i:i + seq_length])
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)

# --- 3. MASTER EXECUTION ---
def run_experiment():
    print("Loading clean ground truth checkpoint...")
    df = pd.read_csv('master_df_clean_checkpoint.csv')
    
    # 1. Calculate Target Percentage BEFORE Scaling
    df['total_width'] = df['w_tr_left_m'] + df['w_tr_right_m']
    df['offset_percentage'] = df['signed_offset_m'] / df['total_width']
    
    features = [
        'w_tr_right_m', 'w_tr_left_m', 'signed_curvature', 
        'lookahead_50m', 'lookahead_100m', 'lookahead_150m',
        'delta_curve_100_50', 'delta_curve_150_100'
    ]
    
    gkf = GroupKFold(n_splits=5)
    fold_maes = []
    
    print("\nStarting 5-Fold Cross Validation...")
    
    for fold, (train_idx, test_idx) in enumerate(gkf.split(df, groups=df['track_name'])):
        train_df = df.iloc[train_idx].copy()
        test_df = df.iloc[test_idx].copy()
        
        test_tracks = test_df['track_name'].unique()
        print(f"\n--- Fold {fold+1}/5 | Held-out tracks: {test_tracks} ---")
        
        # 2. Scale Features safely inside the fold
        scaler = StandardScaler()
        train_df[features] = scaler.fit_transform(train_df[features])
        test_df[features] = scaler.transform(test_df[features])
        
        # 3. Build Tensors
        X_train, y_train = create_seq2seq_data(train_df, features, 'offset_percentage')
        X_test, y_test = create_seq2seq_data(test_df, features, 'offset_percentage')
        
        train_loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(y_train)), batch_size=64, shuffle=True)
        test_loader = DataLoader(TensorDataset(torch.tensor(X_test), torch.tensor(y_test)), batch_size=64, shuffle=False)
        
        # 4. Train Model
        model = RacelineSeq2SeqDilated(len(features), 140)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-4)
        criterion = nn.L1Loss()
        
        best_test_mae, patience, epochs_no_improve = float('inf'), 5, 0
        
        for epoch in range(25): # Capped at 25 for local CPU sanity
            model.train()
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                noise = torch.randn_like(batch_x) * 0.01 # Noise scaled for normalized data
                loss = criterion(model(batch_x + noise), batch_y)
                loss.backward()
                optimizer.step()
                
            model.eval()
            total_test_loss = 0
            with torch.no_grad():
                for batch_x, batch_y in test_loader:
                    total_test_loss += criterion(model(batch_x), batch_y).item()
            
            avg_test_error = total_test_loss / len(test_loader)
            
            if avg_test_error < best_test_mae:
                best_test_mae = avg_test_error
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                
            if epochs_no_improve >= patience:
                break
                
        # 5. Convert Winning Percentage Back to Physical Meters
        avg_test_width = test_df['total_width'].mean()
        final_physical_mae = best_test_mae * avg_test_width
        
        print(f"Fold {fold+1} Optimized MAE: {final_physical_mae:.3f} meters")
        fold_maes.append(final_physical_mae)
        
    print(f"\n=============================================")
    print(f"FINAL CROSS-VALIDATED MAE: {np.mean(fold_maes):.3f} meters ± {np.std(fold_maes):.3f}")
    print(f"=============================================")

if __name__ == "__main__":
    run_experiment()