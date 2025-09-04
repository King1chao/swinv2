import torch
import torch.nn as nn
from timm.models.swin_transformer_v2 import SwinTransformerV2


class MySwinTransformerV2(SwinTransformerV2):
    def forward(self, x, return_all_layers=False):
        x = self.patch_embed(x)
        if self.absolute_pos_embed is not None:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        all_layer_outputs = []

        for i, layer in enumerate(self.layers):
            x = layer(x)
            if return_all_layers:
                all_layer_outputs.append(x.clone())

        x = self.norm(x)  # [B, L, C]

        if return_all_layers:
            all_layer_outputs.append(x.clone())
            return all_layer_outputs

        x = self.avgpool(x.transpose(1, 2))  # [B, C, 1]
        x = torch.flatten(x, 1)             # [B, C]
        x = self.head(x)
        return x
