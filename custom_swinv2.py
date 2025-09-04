# custom_swinv2.py
import torch
import torch.nn as nn
from timm.models.swin_transformer_v2 import SwinTransformerV2

class SwinV2WithFeatures(SwinTransformerV2):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.return_intermediate_layers = [5, 6]  # 你要取的层索引

        # ✅ 手动定义 pos_drop，原始 SwinV2 是在构造函数里定义的
        self.pos_drop = nn.Dropout(p=0.0)

    def forward(self, x):
        intermediate_features = []
    
        x = self.patch_embed(x)  # [B, num_patches, embed_dim]
        x = self.pos_drop(x)
    
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i in self.return_intermediate_layers:
                intermediate_features.append(x.clone())
    
        x = self.norm(x)         # [B, L, 768]
        x = x.mean(dim=1)        # [B, 768]
        x = self.head(x)         # [B, 200]
    
        return x, intermediate_features



