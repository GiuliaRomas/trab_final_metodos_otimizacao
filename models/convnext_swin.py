# Autora: Giulia Katherine Romas Tomazeli

import torch
import torch.nn as nn

from torchvision.models import (convnext_tiny, ConvNeXt_Tiny_Weights, swin_t, Swin_T_Weights)

class AttentionPooling(nn.Module):
    def __init__(self, feature_dim, attention_dim=128):
        super().__init__()
        
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1)
        )

    def forward(self, x):
        """
        x:[B, N, C]
        """
        # [B, N, 1]
        attention_scores = self.attention(x)

        # normaliza os pesos espacialmente
        attention_weights = torch.softmax(attention_scores, dim=1)

        # soma ponderada
        # [B, N, C] * [B, N, 1]
        features = torch.sum(attention_weights * x, dim=1)

        # [B, C]
        return features
    
class ConvNeXtSwin(nn.Module):
    def __init__(self, num_classes, pretrained=True, freeze_backbone=True, hidden_dim=512, dropout=0.4,
                 attention_dim=128, activation="GELU", fusion="concat", classifier_depth=1,
                 branch_mode="hybrid"):
        
        super().__init__()
        
        if branch_mode not in {"convnext", "swin", "hybrid"}:
            raise ValueError(f"branch_mode inválido: {branch_mode}")
        
        self.branch_mode = branch_mode

        # -=-=-=-=- convnext -=-=-=-=- #
        convnext_features = 768
        if branch_mode in {"convnext", "hybrid"}:
            convnext_weights = (ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
            self.convnext = convnext_tiny(weights=convnext_weights)
            convnext_features = self.convnext.classifier[-1].in_features
            self.convnext.classifier[-1] = nn.Identity()
        else:
            self.convnext = None

        # -=-=-=-=- swin-tiny -=-=-=-=- #
        swin_features = 768
        if branch_mode in {"swin", "hybrid"}:
            swin_weights = (Swin_T_Weights.DEFAULT if pretrained else None)
            self.swin = swin_t(weights=swin_weights)
            swin_features = self.swin.head.in_features
            self.swin.head = nn.Identity()
        else:
            self.swin = None

        # -=-=-=-=- congela backbone -=-=-=-=- #
        if freeze_backbone:
            for backbone in (self.convnext, self.swin):
                if backbone is not None:
                    for param in backbone.parameters():
                        param.requires_grad = False

        # -=-=-=-=- attention pooling -=-=-=-=- #
        self.convnext_attention = (AttentionPooling(convnext_features, attention_dim)
                                   if self.convnext is not None else None)
        self.swin_attention = (AttentionPooling(swin_features, attention_dim)
                               if self.swin is not None else None)

        # -=-=-=-=- normalizacao -=-=-=-=- #
        self.convnext_norm = nn.LayerNorm(convnext_features) if self.convnext is not None else None
        self.swin_norm = nn.LayerNorm(swin_features) if self.swin is not None else None

        # -=-=-=-=- classificador -=-=-=-=- #
        if branch_mode == "hybrid" and fusion not in {"concat", "mean", "gated"}:
            raise ValueError(f"fusion inválida: {fusion}")
        if branch_mode != "hybrid" and fusion != "none":
            raise ValueError("fusion deve ser 'none' quando apenas um ramo está ativo")
        if classifier_depth not in {1, 2}:
            raise ValueError("classifier_depth deve ser 1 ou 2")
        activations = {"ReLU": nn.ReLU, "GELU": nn.GELU, "LeakyReLU": nn.LeakyReLU}
        if activation not in activations:
            raise ValueError(f"activation inválida: {activation}")
        self.fusion = fusion
        if branch_mode == "convnext":
            self.convnext_projection = self.swin_projection = self.gate = None
            classifier_input = convnext_features
        elif branch_mode == "swin":
            self.convnext_projection = self.swin_projection = self.gate = None
            classifier_input = swin_features
        elif fusion in {"mean", "gated"}:
            # Mean/gated need aligned branch sizes; learned projections make this valid for unequal backbones.
            self.convnext_projection = nn.Linear(convnext_features, hidden_dim)
            self.swin_projection = nn.Linear(swin_features, hidden_dim)
            self.gate = nn.Linear(2 * hidden_dim, 2) if fusion == "gated" else None
            classifier_input = hidden_dim
        else:
            self.convnext_projection = self.swin_projection = self.gate = None
            classifier_input = convnext_features + swin_features

        layers = []
        for _ in range(classifier_depth):
            layers.extend([nn.Linear(classifier_input, hidden_dim), nn.LayerNorm(hidden_dim),
                           activations[activation](), nn.Dropout(dropout)])
            classifier_input = hidden_dim
        layers.append(nn.Linear(classifier_input, num_classes))
        self.classifier = nn.Sequential(*layers)

    def extract_backbone_features(self, x):
        """Extract frozen spatial maps for repeated head-only architecture evaluations."""
        convnext_features = self.convnext.features(x) if self.convnext is not None else None
        swin_features = self.swin.features(x) if self.swin is not None else None
        if swin_features is not None:
            # torchvision Swin features are BHWC; its final norm lives outside features().
            swin_features = self.swin.norm(swin_features)
        return convnext_features, swin_features

    def forward_from_features(self, convnext_features, swin_features):
        """Run trainable pooling, fusion, and classifier over cached backbone maps."""
        if self.convnext is not None:
            convnext_features = convnext_features.flatten(2).transpose(1, 2)
            convnext_features = self.convnext_norm(self.convnext_attention(convnext_features))
        if self.swin is not None:
            swin_features = swin_features.reshape(swin_features.size(0), -1, swin_features.size(-1))
            swin_features = self.swin_norm(self.swin_attention(swin_features))

        if self.branch_mode == "convnext":
            features = convnext_features
        elif self.branch_mode == "swin":
            features = swin_features
        elif self.fusion == "concat":
            features = torch.cat([convnext_features, swin_features], dim=1)
        else:
            convnext_features = self.convnext_projection(convnext_features)
            swin_features = self.swin_projection(swin_features)
            if self.fusion == "mean":
                features = (convnext_features + swin_features) / 2
            else:
                weights = torch.softmax(self.gate(torch.cat([convnext_features, swin_features], dim=1)), dim=1)
                features = weights[:, :1] * convnext_features + weights[:, 1:] * swin_features

        # -=-=-=-=- classificador -=-=-=-=- #
        output = self.classifier(features)

        return output

    def forward(self, x):
        return self.forward_from_features(*self.extract_backbone_features(x))

def create_model(num_classes, pretrained=True, freeze_backbone=True, hidden_dim=512, dropout=0.4,
                 attention_dim=128, activation="GELU", fusion="concat", classifier_depth=1,
                 branch_mode="hybrid"):
    """
    Cria o modelo híbrido ConvNeXt-Tiny + Swin-Tiny.
    """
    model = ConvNeXtSwin(num_classes=num_classes, pretrained=pretrained, freeze_backbone=freeze_backbone,
                         hidden_dim=hidden_dim, dropout=dropout, attention_dim=attention_dim,
                         activation=activation, fusion=fusion, classifier_depth=classifier_depth,
                         branch_mode=branch_mode)
    return model
