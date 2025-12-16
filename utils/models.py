from torchvision import models, transforms
import torch.nn as nn
import torch


def initialize_model(backbone, num_classes, pretrained=True):
    if backbone == 'resnet18':
        model = models.resnet18(pretrained=pretrained)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, num_classes)
    elif backbone == 'resnet50':
        model = models.resnet50(pretrained=pretrained)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, num_classes)
    elif backbone == 'resnet101':
        model = models.resnet101(pretrained=pretrained)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, num_classes)
    elif backbone == 'vgg16':
        model = models.vgg16(pretrained=pretrained)
        num_ftrs = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(num_ftrs, num_classes)
    elif backbone == 'densenet121':
        model = models.densenet121(pretrained=pretrained)
        num_ftrs = model.classifier.in_features
        model.classifier = nn.Linear(num_ftrs, num_classes)
    elif backbone == 'vit_b_16':
        model = models.vit_b_16(pretrained=pretrained)
        num_ftrs = model.heads.head.in_features
        model.heads.head = nn.Linear(num_ftrs, num_classes)
    elif backbone == 'vit_b_32':
        model = models.vit_b_32(pretrained=pretrained)
        num_ftrs = model.heads.head.in_features
        model.heads.head = nn.Linear(num_ftrs, num_classes)
    else:
        raise ValueError("Invalid backbone model name")
    return model


# class BackboneModel(nn.Module):
#     def __init__(self, backbone_model, num_classes, pretrained=True):
#         """
#         Initializes the ServerTune model with a flexible backbone and configurable number of classes.
#         Args:
#             backbone_model: A string specifying the backbone model (e.g., 'resnet18', 'resnet50').
#             num_classes: An integer specifying the number of output classes.
#             pretrained: A boolean indicating whether to load a pre-trained model.
#         """
#         super(BackboneModel, self).__init__()
#         # Initialize the backbone model dynamically
#         if backbone_model == 'resnet18':
#             self.encoder = models.resnet18(pretrained=pretrained)
#             feature_dim = self.encoder.fc.in_features
#             self.encoder.fc = nn.Identity()  # Remove the classification head
#         elif backbone_model == 'resnet50':
#             self.encoder = models.resnet50(pretrained=pretrained)
#             feature_dim = self.encoder.fc.in_features
#             self.encoder.fc = nn.Identity()
#         elif backbone_model == 'vit_b_16':
#             self.encoder = models.vit_b_16(pretrained=pretrained)
#             feature_dim = self.encoder.heads.head.in_features
#             self.encoder.heads.head = nn.Identity()
#         # Add other backbone options here as needed
#         else:
#             raise ValueError("Unsupported backbone model")
        
#         # Final projection for classification
#         self.final_proj = nn.Sequential(
#             nn.Linear(feature_dim, num_classes)
#         )
    
#     def forward(self, x, get_fea=False, input_image=True):
#         """
#         Forward pass for the ServerTune model.
#         Args:
#             x: Input tensor.
#             get_fea: If True, return the extracted features.
#             input_image: If True, the input is an image and will pass through the encoder.
#         """
#         if input_image:
#             with torch.no_grad():  # Freeze encoder during forward pass
#                 x = self.encoder(x)
        
#         if get_fea:  # Return extracted features
#             return x.view(x.shape[0], -1)
        
#         # Pass features to the final projection
#         out = self.final_proj(x.view(x.shape[0], -1))
#         return out
    

class BackboneModel(nn.Module):
    def __init__(self, backbone_model="resnet18", num_classes=60, pretrained=True, freeze_encoder=True):
        super(BackboneModel, self).__init__()
        # Initialize the backbone dynamically
        if backbone_model == 'resnet18':
            self.encoder = models.resnet18(pretrained=pretrained)
            feature_dim = self.encoder.fc.in_features
            self.encoder.fc = nn.Identity()
        elif backbone_model == 'resnet50':
            self.encoder = models.resnet50(pretrained=pretrained)
            feature_dim = self.encoder.fc.in_features
            self.encoder.fc = nn.Identity()
        elif backbone_model == 'vit_b_16':
            self.encoder = models.vit_b_16(pretrained=pretrained)
            feature_dim = self.encoder.heads.head.in_features
            self.encoder.heads.head = nn.Identity()
        else:
            raise ValueError("Unsupported backbone model")

        # Freeze encoder layers if specified
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        # Final projection for classification
        self.final_proj = nn.Sequential(
            nn.Linear(feature_dim, num_classes)
        )

    def forward(self, x, get_fea=False):
        x = self.encoder(x)  # Always compute gradients if training
        if get_fea:
            return x.view(x.shape[0], -1)
        out = self.final_proj(x.view(x.shape[0], -1))
        return out
    def forward(self, x, get_fea=False):
        x = self.encoder(x)  # Compute encoder output
        x = x.view(x.shape[0], -1)
        if get_fea:
            return x
        out = self.final_proj(x)
        return out

    def extract_features(self, x):
        return self.forward(x, get_fea=True)
    
class ServerTune(nn.Module):
    def __init__(self, classes=60):
        super(ServerTune, self).__init__()
        self.encoder = models.resnet18(pretrained=True)
        self.encoder.fc = nn.Identity()
        self.final_proj = nn.Sequential(
            nn.Linear(512, classes)
        )
    
    def forward(self, x, get_fea=False, input_image=True):
        if input_image:
            with torch.no_grad():  # Freeze encoder during forward pass
                x = self.encoder(x)
        
        if get_fea:  # Return extracted features
            return x.view(x.shape[0], -1)
        
        # Pass features to the final projection
        out = self.final_proj(x.view(x.shape[0], -1))
        return out
    
import torch
import torch.nn as nn

class FusionNetwork(nn.Module):
    def __init__(self, feature_dim, hidden_dim=128, num_heads=4):
        super(FusionNetwork, self).__init__()
        # Multi-head attention expects inputs of shape (seq_len, batch_size, embed_dim)
        self.attention = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=num_heads)
        # A small feed-forward network to fuse the concatenated features
        self.fc = nn.Sequential(
            nn.Linear(2 * feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim)
        )
        
    def forward(self, server_features, local_features):
        """
        server_features: Tensor of shape (B, D) from synthesized data.
        local_features: Tensor of shape (B, D) aggregated from client data.
        """
        # Reshape to (seq_len, batch_size, embed_dim) for attention.
        # Here we treat each feature as a sequence element of length 1.
        query = server_features.unsqueeze(0)  # shape: (1, B, D)
        key   = local_features.unsqueeze(0)   # shape: (1, B, D)
        value = local_features.unsqueeze(0)   # shape: (1, B, D)
        
        attn_output, _ = self.attention(query, key, value)
        attn_output = attn_output.squeeze(0)  # back to (B, D)
        
        # Concatenate the original server features with the attention output
        fused = torch.cat([server_features, attn_output], dim=1)  # shape: (B, 2*D)
        fused = self.fc(fused)  # shape: (B, D)
        return fused


class FusionModel(nn.Module):
    def __init__(self, backbone_model, num_classes, feature_dim, fusion_hidden_dim=128, num_heads=4, pretrained=True, freeze_encoder=True):
        super(FusionModel, self).__init__()
        # Initialize the backbone feature extractor (your provided model)
        self.backbone = BackboneModel(backbone_model, num_classes, pretrained=pretrained, freeze_encoder=freeze_encoder)
        # The fusion module combines server features and client features.
        self.fusion_net = FusionNetwork(feature_dim, hidden_dim=fusion_hidden_dim, num_heads=num_heads)
        # A classifier layer (could be a simple linear layer)
        self.classifier = nn.Linear(feature_dim, num_classes)
    
    def forward(self, server_data, local_features):
        """
        server_data: Batch of synthesized images from dataloader['train'].
        local_features: Aggregated local feature embeddings, assumed to be of shape (B, D)
                        or repeated per sample if a single aggregated vector is used.
        """
        # Extract features from the synthesized (server) images.
        server_features = self.backbone.extract_features(server_data)  # shape: (B, D)
        # Fuse with the aggregated local features.
        fused_features = self.fusion_net(server_features, local_features)
        # Classify using the fused representation.
        output = self.classifier(fused_features)
        return output
    

    