from typing import List, Union, Optional, Tuple, Dict
from tqdm import tqdm
import copy
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader#, Subset

from layers import StochasticShift

class OneHotEncoder:
    def __init__(
        self,
        dna_alphabet: List[str] = list('ACGT')
    ):
        self.dna_alphabet = dna_alphabet
        self.num_class = len(self.dna_alphabet)    
        self.dna_lookup = np.zeros(128, dtype=np.int8)
        self.dna_lookup_mapping = np.array([ ord(char) for char in ( self.dna_alphabet.upper() + self.dna_alphabet.lower() ) ])
        self.dna_lookup[self.dna_lookup_mapping] = np.concatenate([ np.arange(len(self.dna_alphabet)) + 1, np.arange(len(self.dna_alphabet)) + 1])
        
    def encode(
        self,
        sequences: Union[str, List[str]],
        return_inds: bool = False
    ) -> torch.Tensor:
        """
        Args:
            sequences: A single sequence string or list of sequence strings to encode.
            return_inds: return indices instead of one-hot
        
        Returns:
            torch.Tensor: (B, C, L) or (B, L)
        """
        # Handle single sequence case
        single_input = isinstance(sequences, str)
        if single_input:
            sequences = [sequences]
        
        # Convert sequences to bytes for indexing
        max_len = max(len(seq) for seq in sequences)
        batch_size = len(sequences)
    
        seq_bytes = np.zeros((batch_size, max_len), dtype=np.uint8) # Create a byte matrix
        
        for i, seq in enumerate(sequences):
            seq_array = np.frombuffer(seq.encode('ascii'), dtype=np.uint8)
            seq_bytes[i, (max_len-len(seq_array)):max_len] = seq_array
    
        # Apply X_ONEHOT_LOOKUP
        indices = np.zeros_like(seq_bytes, dtype=np.uint8)
        for i in self.dna_lookup_mapping:
            indices[seq_bytes == i] = self.dna_lookup[i]
        
        indices = indices - 1 # Subtract 1 to get proper indexing for one-hot encoding, 0 will be padding which we'll mask out
        indices_tensor = torch.from_numpy(indices)
        mask = (indices_tensor >= 0) & (indices_tensor < self.num_class ) #N becomes zero everywhere
        indices_tensor = torch.where(mask, indices_tensor, torch.zeros_like(indices_tensor)) # Replace -1 indices (padding) with 0
    
        if return_inds:
            return indices_tensor
        else:
            one_hot = F.one_hot(indices_tensor.long(), num_classes=self.num_class) # Generate one-hot encoding
            one_hot = one_hot * mask.unsqueeze(-1) # Apply mask to zero out padding positions
            return one_hot

class SeqDataset(Dataset):
    """
    To be used with torch DataLoader
    """
    def __init__(
        self,
        seqs: torch.Tensor,
        cuts: torch.Tensor,
        libs: torch.Tensor,
        counts: torch.Tensor
    ):
        super().__init__()
        self.seqs = seqs
        self.cuts = cuts
        self.libs = libs
        self.counts = counts
        
    def __len__(self):
        return self.libs.shape[0]
    
    def __getitem__(self, idx):
        return {
            'seqs': self.seqs[idx],
            'cuts': self.cuts[idx],
            'libs': self.libs[idx],
            'counts': self.counts[idx],
        }

def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: Optional[nn.Module] = APARENTLoss(False),
    optimizer: torch.optim.Optimizer,
    shifter: Optional[StochasticShift] = None,
    device: torch.device = torch.device("cuda:0"),
    tqdm_disable: bool = False
) -> Tuple[float, Dict[str, float]]:
    """
    One training loop: forward & backward pass in batches + optimizer step
    """

    # Training phase
    model.train()
    train_loss = 0.0
    num_train_batches = 0

    train_loss_track = []
    pbar = tqdm(dataloader, dynamic_ncols=False, file=sys.stdout, disable=tqdm_disable)
    for i, batch in enumerate(pbar):  
        _x = F.one_hot(batch['seqs'].long(), num_classes=4).transpose(2, 1).float().to(device) # (B, C, L)
        _cuts = batch['cuts'].unsqueeze(1).float().to(device) # (B, C, L)
        _x_shifted, _cuts_shifted = shifter([ _x, _cuts ]) # (B, C, L)
        x = _x_shifted[:, :, 180:180+205] # (B, C, L)
        cuts = _cuts_shifted[:, 0, 180:180+206].clone() # (B, L)
        cuts[:, -1] = _cuts[:, 0, -1] # (B, L)
        iso_norm = model.iso_normalizer(cuts) # (B,)
        cuts_norm = model.cut_normalizer(cuts) # (B, L)
        
        libs = batch['libs'].long().to(device) # (B,)
        counts = batch['counts'] # (B,)
        
        optimizer.zero_grad()
        iso_out, cut_out = model(x, libs, shifter.last_shift)

        loss = criterion(iso_out, cut_out, iso_norm, cuts_norm, None)
        loss.backward()
        #torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()
        
        train_loss_track += [ loss.item() ]
        train_loss += loss.item()
        num_train_batches += 1

        if i>100:
            pbar.set_postfix({'loss': f'{(np.sum(train_loss_track[-100:])/100):.4f}'})
    
    avg_train_loss = train_loss / num_train_batches
    return avg_train_loss

def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: Optional[nn.Module] = APARENTLoss(False),
    device: torch.device = torch.device("cuda:0"),
    tqdm_disable: bool
) -> Tuple[float, Dict[str, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """
    Forward pass in batches and calculate some useful metrics
    """
    
    model.eval()
    val_loss = 0.0
    num_val_batches = 0

    i_target = []
    c_target = []
    i_out = []
    c_out = []
    libs_all = []
    counts_all = []
    with torch.inference_mode():
        for i, batch in enumerate(tqdm(dataloader, disable=tqdm_disable)):
            x = F.one_hot(batch['seqs'].long(), num_classes=4).transpose(2, 1).float()[:, :, 180:180+205].to(device) # (B, C, L)
            _cuts = batch['cuts'].float().to(device) # (B, L)
            cuts = _cuts[:, 180:180+206].clone() # (B, L)
            cuts[:, -1] = _cuts[:, -1] # (B, L)
            iso_norm = model.iso_normalizer(cuts) # (B,)
            cuts_norm = model.cut_normalizer(cuts) # (B, L)
            
            libs = batch['libs'].long().to(device) # (B,)
            counts = batch['counts'] # (B,)
            
            iso_out, cut_out = model(x, libs)
            loss = criterion(iso_out, cut_out, iso_norm, cuts_norm, None)

            val_loss += loss.item()
            num_val_batches += 1

            i_target += [ iso_norm ]
            c_target += [ cuts_norm ]
            i_out += [ iso_out ]
            c_out += [ cut_out ]
            libs_all += [ libs ]
            counts_all += [ counts ]
            
        avg_val_loss = val_loss / num_val_batches

    preds = { 'iso': torch.hstack(i_out).cpu(), 'cuts': torch.vstack(c_out).cpu() }
    targets = { 'iso': torch.hstack(i_target).cpu(), 'cuts': torch.vstack(c_target).cpu() }

    return avg_val_loss, preds, targets, torch.hstack(libs_all).cpu(), torch.hstack(counts_all).cpu()
    
def train_with_validation(
    model: nn.Module, 
    train_loader: DataLoader, 
    val_loader: DataLoader, 
    criterion: nn.Module, 
    criterion_eval: nn.Module, 
    optimizer: torch.optim.Optimizer,
    shifter: StochasticShift,
    num_epochs: int, 
    patience: int,
    device: torch.device,
    save_path: str,
    tqdm_disable: bool
):
    """
    Training loop wrapper; with early stopping on no improvement to validation loss
    """
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0

    history_train_loss = []
    history_val_loss = []
    
    for epoch in range(num_epochs):
        train_loss = train_epoch(
            model, 
            train_loader, 
            criterion, 
            optimizer, 
            shifter,
            device,
            tqdm_disable
        )

        val_loss, _, _, _, _ = evaluate(
            model, 
            val_loader, 
            criterion_eval,
            device,
            tqdm_disable
        )

        history_val_loss += [ val_loss ]
        print(f'  Epoch {epoch+1}/{num_epochs}: Train Loss: {train_loss:.6f}, 'f'Val Loss: {val_loss:.6f}')
    
        if val_loss == np.min(history_val_loss):
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
            
            print('saving')
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'  Early stopping at epoch {epoch+1}')
                break
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, history_train_loss, history_val_loss