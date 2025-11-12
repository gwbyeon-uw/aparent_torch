from typing import Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F

class APARENTConvNet(nn.Module):
    """
    https://github.com/johli/aparent-resnet/blob/master/aparent/model/aparent_model_plasmid.py

    -1x ConvBlock: Conv -> ReLU -> MaxPool -> Conv -> ReLU -> Dense -> ReLU -> Dropout
    -256 dim hidden + 13 library type 0/1 = 269 channels
    -Two projection heads, for isoform output and per-position cut probability
    """
    def __init__(self):-+
        super().__init__()

        self.conv1 = nn.Conv1d(in_channels=4, out_channels=96, kernel_size=8, padding="same")
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(in_channels=96, out_channels=128, kernel_size=6, padding="same")
        self.fc = None  # Linear, 256; initialized on first forward
        self.dropout = nn.Dropout(0.2)

        # Output heads
        self.fc_iso = nn.Linear(269, 1) # 256 (shared) + 13 (lib_input) = 269
        self.fc_cut = nn.Linear(269, 206)
        
        # Initialized with zeros
        nn.init.zeros_(self.fc_iso.weight)
        nn.init.zeros_(self.fc_iso.bias)
        nn.init.zeros_(self.fc_cut.weight)
        nn.init.zeros_(self.fc_cut.bias)
        
    def forward(self, seq_input, lib_input):
        """
        Args:
            seq_input: (B, C, L)
            lib_input: (B, 13)
        Returns:
            iso_out: (B) - isoform probability
            cut_out: (B, L) - cut position probabilities
        """
        x = F.relu(self.conv1(seq_input)) # Conv1 + ReLU, (B, C, L)
        x = self.pool1(x) # Pool, (B, C, L)
        x = F.relu(self.conv2(x)) # Conv2 + ReLU, (B, C, L)
        x = x.view(x.size(0), -1) # Flatten, (B, CxL)
        
        if self.fc is None: 
            self.fc = nn.Linear(x.size(1), 256).to(x.device) # Initialize fc layer with the right size if not done yet, (B, CxL)
        
        x = F.relu(self.fc(x)) # Dense + ReLU, (B, CxL)
        x = self.dropout(x) # (B, CxL)
        
        combined = torch.cat([x, lib_input], dim=1) # Concatenate with library input, (B, CxL)

        iso_out = torch.sigmoid(self.fc_iso(combined)).squeeze(1) # Isoform output, (B, )
        cut_out = self.fc_cut(combined).softmax(-1) # Cut output (B, L)
        
        return iso_out, cut_out

class ResidualBlock(nn.Module):
    """
    -1x ResBlock: BN -> ReLU -> Conv -> BN -> ReLU -> Conv -> Dropout; + input
    """
    
    def __init__(
        self, 
        channels: int = 64, 
        kernel_size: int = 8, 
        dilation: int = 1,
        dropout: float = 0.0
    ):
        super().__init__()
        
        self.bn1 = nn.BatchNorm1d(channels, eps=0.001, momentum=0.01)
        self.conv1 = nn.Conv1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding='same'
        )
        
        self.bn2 = nn.BatchNorm1d(channels, eps=0.001, momentum=0.01)
        self.conv2 = nn.Conv1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding='same'
        )

        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, L)
        Returns:
            (B, C, L)
        """
        identity = x # For skip
        
        out = self.bn1(x) 
        out = F.relu(out)
        out = self.conv1(out)
        
        out = self.bn2(out)
        out = F.relu(out)
        out = self.conv2(out)
        
        if self.dropout is not None:
            out = self.dropout(out)
        
        return out + identity # Skip connection

class ResidualGroup(nn.Module):
    """
    A group of ResBlocks with additional skips
    
    skip_conv -> skip_out
    [ResBlock x N] -> output
    output = output, skip_out
    """
    
    def __init__(
        self,
        channels: int,
        num_blocks: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.0
    ):
        super().__init__()
        
        # Skip connection
        self.skip_conv = nn.Conv1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=1,
            padding='same'
        )
        
        # Stack of residual blocks
        self.blocks = nn.ModuleList([
            ResidualBlock(
                channels=channels,
                kernel_size=kernel_size,
                dilation=dilation,
                dropout=dropout
            )
            for _ in range(num_blocks)
        ])
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, L)
        Returns:
            (B, C, L), (B, C, L)
        """
        # Skip connection
        skip = self.skip_conv(x)
        
        # Apply residual blocks
        out = x
        for block in self.blocks:
            out = block(out)
        
        # Add skip connection
        return out, skip

class ResidualNetwork(nn.Module):
    """
    initial_conv -> [ResidualGroup x N] -> last_conv -> +skips from each group -> final_conv
    """
    
    def __init__(
        self,
        input_channels: int = 4,
        hidden_channels: int = 32,
        num_groups: int = 7,
        blocks_per_group: int = 4,
        kernel_size: int = 3,
        dilation_rates: list = None, # [1, 2, 4, 8, 4, 2, 1]
        dropout: float = 0.0
    ):
        super().__init__()
        
        if dilation_rates is None:
            dilation_rates = [1] * num_groups
        
        assert len(dilation_rates) == num_groups
        
        self.initial_conv = nn.Conv1d(
            in_channels=input_channels,
            out_channels=hidden_channels,
            kernel_size=1,
            padding='same'
        )
        
        self.groups = nn.ModuleList([
            ResidualGroup(
                channels=hidden_channels,
                num_blocks=blocks_per_group,
                kernel_size=kernel_size,
                dilation=dilation_rates[i],
                dropout=dropout
            )
            for i in range(num_groups)
        ])

        self.last_conv = nn.Conv1d(
            in_channels=hidden_channels,
            out_channels=hidden_channels,
            kernel_size=1,
            padding='same'
        )
        
        self.final_conv = nn.Conv1d(
            in_channels=hidden_channels,
            out_channels=1,
            kernel_size=1,
            padding='same'
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, L)
        Returns:
            (B, 1, L)
        """
        x = self.initial_conv(x) # Initial projection

        # Apply ResBlocks
        skip_outs = []
        for group in self.groups:
            x, skip_out = group(x)
            skip_outs += [ skip_out ] # Skips connections from each block

        x = self.last_conv(x) # Projection

        for skip_out in skip_outs: # Skip connections from each block
            x += skip_out
        
        x = self.final_conv(x) # Final projection
        
        return x

class LibraryBias(nn.Module):
    """
    Learnable library-specific / position-specific bias for batch correction
    """
    
    def __init__(self, num_libraries: int, seq_len: int):
        super().__init__()
        
        self.bias = nn.Parameter(torch.zeros(num_libraries, seq_len)) # Learnable bias for each library and position
        nn.init.zeros_(self.bias) # Initialize with zero weights
    
    def forward(self, lib_indices: torch.Tensor) -> torch.Tensor:
        """
        Args:
            lib_indices: (B,) - library indices for each sample
        Returns:
            (B, L) - position-specific biases for the library index
        """
        # Select biases for each sample's library
        return self.bias[lib_indices]  # (B, L)

class APARENTResNet(nn.Module):
    """
    https://github.com/johli/aparent-resnet/blob/master/aparent/model/aparent_model_plasmid_resnet.py
    """
    
    def __init__(
        self,
        seq_len: int = 205,
        num_libraries: int = 13,
        hidden_channels: int = 32,
        num_groups: int = 7,
        blocks_per_group: int = 4,
        kernel_size: int = 3,
        dilation_rates: list = None,
        dropout: float = 0.25,
        proximal_start: int = 80,
        proximal_end: int = 110
    ):
        super().__init__()
        
        if dilation_rates is None:
            dilation_rates = [1, 2, 4, 8, 4, 2, 1]
        
        self.seq_len = seq_len
        self.proximal_start = proximal_start
        self.proximal_end = proximal_end
        self.output_len = seq_len + 1  # Extended by 1

        # Residual network for sequence processing
        self.resnet = ResidualNetwork(
            input_channels=4,  # One-hot encoded DNA
            hidden_channels=hidden_channels,
            num_groups=num_groups,
            blocks_per_group=blocks_per_group,
            kernel_size=kernel_size,
            dilation_rates=dilation_rates,
            dropout=dropout
        )
        
        # Library-specific bias
        self.library_bias = LibraryBias(
            num_libraries=num_libraries,
            seq_len=self.output_len
        )

    def iso_normalizer(self, x): # (B, L)
        norm = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        mask = x.sum(-1)>0
        norm[mask] = x[mask, self.proximal_start:self.proximal_end].sum(-1)/x[mask].sum(-1)    
        return norm

    def cut_normalizer(self, x):  # (B, L)
        norm = x.clone()
        mask = x.sum(-1)>0
        norm[mask] = x[mask]/x[mask].sum(-1, keepdim=True)
        return norm
    
    def forward(
        self, 
        seq: torch.Tensor, 
        lib_idx: torch.Tensor,
        shift: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            seq: (batch, 4, seq_len) - one-hot encoded sequence
            lib_idx: (batch,) - library index for each sample (0 to num_libraries-1)
        
        Returns:
            iso_prob: (batch,) - isoform probability
            cut_prob: (batch, seq_len+1) - cut site probability distribution
        """
        cut_score = self.resnet(seq)  # (B, 1, seq_len)
        zero_pad = torch.zeros(seq.shape[0], 1, 1, device=cut_score.device) # (B, 1, 1)
        cut_score = torch.cat([cut_score, zero_pad], dim=2).squeeze(1)  # Extend by 1 position (add zero at position 206), (B, seq_len+1)
        
        lib_bias = self.library_bias(lib_idx)  # Add library-specific bias, (B, seq_len+1) 
        cut_prob = (cut_score + lib_bias).softmax(-1) # (B, seq_len+1)
        
        # Calculate isoform probability (sum over proximal region)
        if self.training and (shift is not None): # Unshift to match proximal start/end positions across batch if shifted for training; this is an add-on vs. original
            unshifted_cut_prob = StochasticShift.shift(cut_prob.unsqueeze(1), -shift).squeeze(1)
            iso_prob = unshifted_cut_prob[:, self.proximal_start:self.proximal_end].sum(dim=1)
        else:
            iso_prob = cut_prob[:, self.proximal_start:self.proximal_end].sum(dim=1)
            
        return iso_prob, cut_prob

class APARENTLoss(nn.Module):
    """
    Combined weight for cut site distribution and isoform probability
    """
    
    def __init__(self, use_sample_weights: bool = False, epsilon: float = 1e-7):
        super().__init__()
        self.use_sample_weights = use_sample_weights
        self.epsilon = epsilon # Epsilon for clamping
    
    def get_sample_weights(self, counts: torch.Tensor, batch_size: int) -> torch.Tensor:
        """
        Loss weights = log2(1 + counts), normalized to sum to batch_size
        """
        weights = torch.log2(1.0 + counts) # B
        return (weights / weights.sum()) * batch_size # B
    
    def iso_sigmoid_kl_divergence(
        self, 
        pred: torch.Tensor, 
        target: torch.Tensor, 
        counts: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Sigmoid KL divergence used for iso_prob
        
        Args:
            pred: B
            target: B
            counts: B
        
        Returns:
            B
        """
        # Clipping
        pred = torch.clamp(pred, min=self.epsilon, max=1.0 - self.epsilon) # B
        target = torch.clamp(target, min=self.epsilon, max=1.0 - self.epsilon) # B
        
        sigmoid_kl = (
            target * torch.log(target / pred) +
            (1 - target) * torch.log((1 - target) / (1 - pred))
        )
        
        if self.use_sample_weights and counts is not None:
            sigmoid_kl *= self.get_sample_weights(counts, pred.shape[0]) # B
        
        return sigmoid_kl # B
    
    def cut_kl_divergence(
        self, 
        pred: torch.Tensor, 
        target: torch.Tensor, 
        counts: torch.Tensor = None
    ) -> torch.Tensor:
        """
        KL divergence, for cut_prob per position, count weighting
        
        Args:
            pred: (B, L)
            target: (B, L)
            counts: B
        
        Returns:
            B
        """
        # Clipping
        pred = torch.clamp(pred, min=self.epsilon, max=1.0 - self.epsilon)
        target = torch.clamp(target, min=self.epsilon, max=1.0 - self.epsilon)
        
        kl = (target * torch.log(target / pred)).sum(dim=-1) # # KL div, summed over length, B
        
        if self.use_sample_weights and counts is not None:
            kl *= self.get_sample_weights(counts, pred.shape[0]) # B
        
        return kl # B
    
    def forward(
        self,
        pred_iso: torch.Tensor,
        pred_cut: torch.Tensor,
        target_iso: torch.Tensor,
        target_cut: torch.Tensor,
        counts: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            pred_iso: B
            pred_cut: (B, L)
            target_iso: B
            target_cut: (B, L)
            counts: B - optional sample counts for weighting
        
        Returns:
            Total scalar loss, (1, )
        """
        iso_loss = self.iso_sigmoid_kl_divergence(pred_iso, target_iso, counts)
        cut_loss = self.cut_kl_divergence(pred_cut, target_cut, counts)
        
        total_loss = 0.5 * iso_loss + 0.5 * cut_loss # Equal weighting
        
        return total_loss.sum()

class StochasticShift(nn.Module):
    """Stochastically shift a pair of tensor along L"""

    def __init__(
        self, 
        shift_range: Optional[torch.Tensor] = None, 
        shift_probs: Optional[torch.Tensor] = None
    ):
        super().__init__()
        self.shift_range = shift_range
        self.shift_probs = shift_probs
        self.last_shift = None
        
    def forward(self, tensors: List[torch.Tensor]): # (B, C, L), all tensors must have the same B and L and same device
        if self.training:
            B = tensors[0].shape[0]
            L = tensors[0].shape[-1]
            shift_i = torch.multinomial(self.shift_probs.to(tensors[0].device), tensors[0].shape[0], replacement=True)
            self.last_shift = self.shift_range.to(tensors[0].device)[shift_i].to(tensors[0].device) # Save last random shift values across batch
            return [ StochasticShift.shift(tensor, self.last_shift) for tensor in tensors ]
        else:
            return tensors

    def _set_bellcurve_shifter(self, start: int, end: int):
        """
        get_bellcurve_shifter from https://github.com/johli/isolearn/blob/master/isolearn/generator/isolearn_generator.py
        """
        shift_range = torch.arange(start, end)
        shift_probs = torch.zeros(shift_range.shape[0])
        shift_probs[:] = 0.1 / float(shift_range.shape[0] - 11)
        shift_probs[int(shift_range.shape[0]/2)] = 0.5
        shift_probs[int(shift_range.shape[0]/2)-5:int(shift_range.shape[0]/2)] = 0.2 / 5.
        shift_probs[int(shift_range.shape[0]/2)+1:int(shift_range.shape[0]/2)+1+5] = 0.2 / 5.
        shift_probs /= torch.sum(shift_probs)
        self.shift_range = shift_range
        self.shift_probs = shift_probs
    
    @staticmethod
    def shift(x, shifts):
        """
        Shift B, C, L tensor along L by variable amounts per batch.
        
        Args:
            x: (B, C, L)
            shifts: Tensor of shape (B,) with signed integers; positive = right, negative = left
        
        Returns:
            Shifted tensor of shape (B, C, L), padded with zeros if outside range
        """
        B, C, L = x.shape
        device = x.device
        
        base_indices = torch.arange(L, device=device) # Create base indices for the L dimension: (L,)
        indices = base_indices.view(1, 1, L) - shifts.view(B, 1, 1) # Expand to (B, 1, L) and subtract shifts to get source indices
        indices = indices.expand(B, C, L) # Expand indices to (B, C, L)
        valid_mask = (indices >= 0) & (indices < L) # Create mask for valid indices
        indices_clamped = indices.clamp(0, L - 1) # Clamp indices to valid range for gather
        result = torch.gather(x, dim=2, index=indices_clamped) # Gather values
        result = result * valid_mask # Zero out invalid positions
        
        return result