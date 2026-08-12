import torch
from torch import nn
from torch.nn import functional as F
from collections import OrderedDict
from src.models.multitask.MTnnUNet import conv1x1, conv3x3, ConvInNormLeReLU, LevelBlock


class MTnnUNet_AttributeGuided(nn.Module):
    """
    Multi-task nnU-Net with Attribute-Guided Classification Branch
    
    This class extends MTnnUNet for Multi-task segmentation and classification with attribute guidance.
    The classification branch has three outputs:
    1. Direct classification (cls_logits)
    2. Attribute-guided classification (attr_cls_logits)
    3. Fused classification (fus_logits)
    """

    def __init__(self, sequences, regions, n_classes=3, num_attrs=50, attr_emb_dim=512, 
                 common_dim=512, fusion_weight=0.7, temperature=1.0):
        super().__init__()

        widths = [32, 64, 128, 256, 320]

        self.n_classes = n_classes
        if n_classes == 2:
            self.n_classes = 1
        
        self.num_attrs = num_attrs
        self.attr_emb_dim = attr_emb_dim
        self.common_dim = common_dim
        self.temperature = nn.Parameter(torch.tensor(temperature))

        # Encoders (shared with segmentation)
        self.encoder1 = LevelBlock(sequences, widths[0], widths[0])
        self.encoder2 = LevelBlock(widths[0], widths[1], widths[1])
        self.encoder3 = LevelBlock(widths[1], widths[2], widths[2])
        self.encoder4 = LevelBlock(widths[2], widths[3], widths[3])
        self.encoder5 = LevelBlock(widths[3], widths[4], widths[4])

        # Bottleneck
        self.bottleneck = LevelBlock(widths[4], widths[4], widths[4])

        # Decoders (for segmentation)
        self.decoder5 = LevelBlock(widths[4] + widths[4], widths[3], widths[3])
        self.decoder4 = LevelBlock(widths[3] + widths[3], widths[2], widths[2])
        self.decoder3 = LevelBlock(widths[2] + widths[2], widths[1], widths[1])
        self.decoder2 = LevelBlock(widths[1] + widths[1], widths[0], widths[0])
        self.decoder1 = LevelBlock(widths[0] + widths[0], widths[0], widths[0] // 2)

        # Upsample layers
        self.upsample5 = nn.ConvTranspose2d(widths[4], widths[4], kernel_size=2, stride=2)
        self.upsample4 = nn.ConvTranspose2d(widths[3], widths[3], kernel_size=2, stride=2)
        self.upsample3 = nn.ConvTranspose2d(widths[2], widths[2], kernel_size=2, stride=2)
        self.upsample2 = nn.ConvTranspose2d(widths[1], widths[1], kernel_size=2, stride=2)
        self.upsample1 = nn.ConvTranspose2d(widths[0], widths[0], kernel_size=2, stride=2)

        # Downsample and output steps
        self.downsample = nn.MaxPool2d(2, 2)

        # Segmentation outputs
        self.output4 = nn.Sequential(
            nn.ConvTranspose2d(widths[2], widths[2], kernel_size=8, stride=8),
            conv1x1(widths[2], regions)
        )
        self.output3 = nn.Sequential(
            nn.ConvTranspose2d(widths[1], widths[1], kernel_size=4, stride=4),
            conv1x1(widths[1], regions)
        )
        self.output2 = nn.Sequential(
            nn.ConvTranspose2d(widths[0], widths[0], kernel_size=2, stride=2),
            conv1x1(widths[0], regions)
        )
        self.output1 = conv1x1(widths[0] // 2, regions)

        self.weights_initialization()

        # ========== Classification Branch: Direct Classification ==========
        self.process_encoder_5 = ConvInNormLeReLU(widths[4], widths[4])
        self.process_decoder_5 = ConvInNormLeReLU(widths[3], widths[4])
        self.cls_fc = nn.Sequential(
            ConvInNormLeReLU(widths[4] * 3, 512),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, self.n_classes)
        )
        self.cls_dropout = nn.Dropout(0.1)

        # ========== Classification Branch: Attribute-Guided ==========
        # Projection layers: align visual and attribute feature dimensions
        self.proj_vis = nn.Sequential(
            nn.Linear(widths[4], common_dim),
            nn.Dropout(0.4)
        )
        self.proj_attr = nn.Sequential(
            nn.Linear(attr_emb_dim, common_dim),
            nn.Dropout(0.2)
        )

        # Class-attribute mapping matrix (will be set externally, REQUIRED for attribute-guided branch)
        # Initialize as None to force explicit setting
        self.register_buffer("class_attr_map", None)

        # Fusion weight (learnable, constrained to [0,1] with sigmoid)
        self.fusion_weight = nn.Parameter(torch.tensor(fusion_weight))

    def weights_initialization(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def ClsBySimilar(self, x_vis_patches, attr_protos):
        """
        Compute attribute prediction through patch-level cosine similarity
        
        Args:
            x_vis_patches: (batch_size, num_patches, common_dim) - projected visual patch features
            attr_protos: (num_attrs, common_dim) - projected attribute prototypes
        
        Returns:
            attr_logits: (batch_size, num_attrs) - attribute prediction scores
            patch_similarity: (batch_size, num_attrs, num_patches) - patch similarity map
        """
        batch_size, num_patches, _ = x_vis_patches.shape

        # Normalize
        x_vis_patches_norm = F.normalize(x_vis_patches, p=2, dim=2)  # (B, N, common_dim)
        attr_protos_norm = F.normalize(attr_protos, p=2, dim=1)  # (num_attrs, common_dim)

        # Compute cosine similarity between each patch and each attribute
        attr_protos_expanded = attr_protos_norm.unsqueeze(0).expand(batch_size, -1, -1).transpose(1, 2)  # (B, common_dim, num_attrs)
        cosine_sim = torch.bmm(x_vis_patches_norm, attr_protos_expanded)  # (B, N, num_attrs)
        patch_similarity = cosine_sim.permute(0, 2, 1)  # (B, num_attrs, N)

        # Use softmax-weighted aggregation
        similarity_weights = F.softmax(patch_similarity * 2.0, dim=2)  # (B, num_attrs, N)
        attr_logits = (patch_similarity * similarity_weights).sum(dim=2)  # (B, num_attrs)

        # Temperature scaling
        attr_logits = attr_logits / (self.temperature * 1.2)

        return attr_logits, patch_similarity

    def attribute_to_class(self, attr_embed, patch_similarity=None):
        """
        Convert attribute predictions to classification predictions
        
        Args:
            attr_embed: (batch_size, num_attrs) - attribute prediction scores/probabilities
            patch_similarity: (batch_size, num_attrs, num_patches) - patch similarity (optional, not used currently)
        
        Returns:
            attr_cls_logits: (batch_size, num_classes) - classification prediction from attributes
        """
        batch_size = attr_embed.shape[0]
        num_classes = self.class_attr_map.shape[0]
        device = attr_embed.device

        attr_weights = attr_embed  # (B, num_attrs)
        attr_cls_logits = torch.zeros(batch_size, num_classes, device=device)

        for class_idx in range(num_classes):
            class_attrs_mask = self.class_attr_map[class_idx]  # (num_attrs,)
            num_class_attrs = class_attrs_mask.sum().item()

            if num_class_attrs > 0:
                masked_attr_scores = attr_embed * class_attrs_mask.unsqueeze(0)  # (batch_size, num_attrs)
                masked_weights = attr_weights * class_attrs_mask.unsqueeze(0)  # (batch_size, num_attrs)

                # Weighted average: higher-scoring attributes have more weight
                weighted_sum = (masked_attr_scores * masked_weights).sum(dim=1)  # (batch_size,)
                weight_sum = masked_weights.sum(dim=1)  # (batch_size,)
                class_score = weighted_sum / (weight_sum + 1e-8)  # (batch_size,)

                attr_cls_logits[:, class_idx] = class_score
            else:
                attr_cls_logits[:, class_idx] = -1e6

        # Scale to logits space to match branch 1's logits scale
        attr_cls_logits = (attr_cls_logits - 0.5) * 20.0

        return attr_cls_logits

    def forward(self, x, attrs_matrix):
        """
        Forward pass
        
        Args:
            x: (batch_size, channels, H, W) - input image
            attrs_matrix: (num_attrs, attr_emb_dim) - attribute embedding matrix (REQUIRED)
        
        Returns:
            classification_outputs: dict with cls_logits, attr_cls_logits, fus_logits, etc.
            segmentation_outputs: list of segmentation outputs [output4, output3, output2, output1]
        """
        if attrs_matrix is None:
            raise ValueError("attrs_matrix is REQUIRED for attribute-guided model. Cannot be None.")
        # Encoding phase (shared)
        e1 = self.encoder1(x)
        p1 = self.downsample(e1)
        e2 = self.encoder2(p1)
        p2 = self.downsample(e2)
        e3 = self.encoder3(p2)
        p3 = self.downsample(e3)
        e4 = self.encoder4(p3)
        p4 = self.downsample(e4)
        e5 = self.encoder5(p4)
        p5 = self.downsample(e5)

        # Bottleneck
        bottleneck = self.bottleneck(p5)

        # Decoding phase + skip connections (for segmentation)
        up5 = self.upsample5(bottleneck)
        d5 = self.decoder5(torch.cat([e5, up5], dim=1))
        up4 = self.upsample4(d5)
        d4 = self.decoder4(torch.cat([e4, up4], dim=1))
        up3 = self.upsample3(d4)
        d3 = self.decoder3(torch.cat([e3, up3], dim=1))
        up2 = self.upsample2(d3)
        d2 = self.decoder2(torch.cat([e2, up2], dim=1))
        up1 = self.upsample1(d2)
        d1 = self.decoder1(torch.cat([e1, up1], dim=1))

        # Segmentation outputs
        output4 = self.output4(d4)
        output3 = self.output3(d3)
        output2 = self.output2(d2)
        output1 = self.output1(d1)

        # ========== Classification Branch ==========
        # Extract features for classification
        features_extracted = torch.cat([
            self.process_encoder_5(e5), 
            self.upsample5(bottleneck), 
            self.process_decoder_5(d5)
        ], dim=1)
        
        # Branch 1: Direct classification
        cls_logits = self.cls_fc(features_extracted)
        cls_logits = self.cls_dropout(cls_logits)

        # Branch 2: Attribute-guided classification (REQUIRED)
        # Get global visual feature (from e5)
        B, C, H, W = e5.shape
        x_vis_global = F.adaptive_avg_pool2d(e5, (1, 1)).squeeze(-1).squeeze(-1)  # (B, C)
        
        # Get patch features from encoder (for attribute matching)
        # Use e5 (highest level features) and reshape to patches
        x_vis_patches_raw = e5.view(B, C, H * W).permute(0, 2, 1)  # (B, H*W, C)

        # Project attribute embeddings to common dimension
        if attrs_matrix is None:
            raise ValueError("attrs_matrix is REQUIRED for attribute-guided model. Cannot be None.")
        if attrs_matrix.shape[0] != self.num_attrs:
            raise ValueError(f"Expected {self.num_attrs} attributes in attrs_matrix, got {attrs_matrix.shape[0]}")
        if attrs_matrix.shape[1] != self.attr_emb_dim:
            raise ValueError(f"Expected embedding dim {self.attr_emb_dim} in attrs_matrix, got {attrs_matrix.shape[1]}")

        x_attr = self.proj_attr(attrs_matrix)  # (num_attrs, common_dim)
        x_vis_proj = self.proj_vis(x_vis_global)  # (batch_size, common_dim)

        # Normalize
        x_attr = F.normalize(x_attr, p=2, dim=-1)
        x_vis_proj = F.normalize(x_vis_proj, p=2, dim=-1)

        # Project patch features to common dimension
        B, N, C_patch = x_vis_patches_raw.shape
        x_vis_patches_flat = x_vis_patches_raw.contiguous().view(B * N, C_patch)
        x_vis_patches_proj_flat = self.proj_vis(x_vis_patches_flat)  # (B*N, common_dim)
        x_vis_patches_proj = x_vis_patches_proj_flat.view(B, N, self.common_dim)
        x_vis_patches_proj = F.normalize(x_vis_patches_proj, p=2, dim=2)

        # Attribute prediction through patch similarity
        attr_logits, patch_similarity = self.ClsBySimilar(x_vis_patches_proj, x_attr)  # (B, num_attrs), (B, num_attrs, N)
        attr_probs = torch.sigmoid(attr_logits)  # (batch_size, num_attrs)

        # Convert attribute predictions to classification predictions
        # Check if class_attr_map is properly initialized
        if self.class_attr_map is None or self.class_attr_map.numel() == 0:
            raise ValueError("class_attr_map is not initialized. Must be set before forward pass.")
        if self.class_attr_map.shape[0] != self.n_classes:
            raise ValueError(f"class_attr_map shape mismatch: expected {self.n_classes} classes, got {self.class_attr_map.shape[0]}")
        if self.class_attr_map.shape[1] != self.num_attrs:
            raise ValueError(f"class_attr_map shape mismatch: expected {self.num_attrs} attributes, got {self.class_attr_map.shape[1]}")
        
        attr_cls_logits = self.attribute_to_class(attr_probs, patch_similarity=patch_similarity)  # (batch_size, num_classes)

        # Fusion: combine two branches
        fusion_weight = torch.sigmoid(self.fusion_weight)
        cls_logits_scaled = cls_logits / self.temperature
        attr_cls_logits_scaled = attr_cls_logits / self.temperature
        alpha = fusion_weight
        beta = 1 - fusion_weight
        fus_logits = alpha * cls_logits_scaled + beta * attr_cls_logits_scaled

        classification_outputs = {
            'cls_logits': cls_logits,
            'attr_logits': attr_logits,
            'attr_cls_logits': attr_cls_logits,
            'fus_logits': fus_logits,
            'vis_embed': x_vis_proj,  # Visual embedding for regularization (consistent with reference)
            'attr_embed': attr_probs,
            'patch_similarity': patch_similarity,
        }

        # Return format: classification_outputs (dict), segmentation_outputs (list)
        # classification_outputs contains: cls_logits, attr_cls_logits, fus_logits, etc.
        return classification_outputs, [output4, output3, output2, output1]


if __name__ == "__main__":
    seq_input = torch.rand(1, 1, 128, 128)
    attr_emb = torch.rand(50, 512)  # 50 attributes, 512-dim embeddings
    class_attr_map = torch.rand(3, 50)  # 3 classes, 50 attributes

    model = MTnnUNet_AttributeGuided(sequences=1, regions=1, n_classes=3, num_attrs=50, attr_emb_dim=512)
    # Set class_attr_map (REQUIRED)
    model.register_buffer("class_attr_map", class_attr_map)
    
    cls_outputs, seg_outputs = model(seq_input, attrs_matrix=attr_emb)
    
    print("Classification outputs keys:", cls_outputs.keys())
    print("cls_logits shape:", cls_outputs['cls_logits'].shape)
    print("attr_cls_logits shape:", cls_outputs['attr_cls_logits'].shape)
    print("fus_logits shape:", cls_outputs['fus_logits'].shape)
    print("Segmentation outputs:", len(seg_outputs))
    
    # Test error handling
    try:
        model(seq_input, attrs_matrix=None)
        print("ERROR: Should have raised ValueError for None attrs_matrix")
    except ValueError as e:
        print(f"✓ Correctly raised error for None attrs_matrix: {e}")
