import torch
import math

class PatchEmbedding(torch.nn.Module):
    def __init__(self, conf):
        super().__init__()
        self.img_size = conf["img_size"]
        self.patch_size = conf["patch_size"]
        self.num_channels = conf["num_channels"]
        self.hidden_size = conf["hidden_size"]

        self.num_patches = (self.img_size // self.patch_size) ** 2
        self.proj = torch.nn.Conv2d(self.num_channels, self.hidden_size, kernel_size=self.patch_size, stride=self.patch_size)

    def forward(self, x): # x shape: (patch_size, num_channels, img_size, img_size) -> (patch_size, num_patches, hidden_size)
        return self.proj(x).flatten(2).transpose(1, 2)
    
class Embedding(torch.nn.Module):
    def __init__(self, conf):
        super().__init__()
        self.conf = conf
        self.patch_embed = PatchEmbedding(conf)

        self.cls_token = torch.nn.Parameter(torch.randn(1, 1, conf["hidden_size"]))
        self.pos_embed = torch.nn.Parameter(torch.randn(1, self.patch_embed.num_patches + 1, conf["hidden_size"]))
        self.dropout = torch.nn.Dropout(conf["hidden_drop_prob"])

    def forward(self, x):
        x = self.patch_embed(x)
        batch_size, _, _ = x.size()
        
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.dropout(x)
        return x
    
class AttentionHead(torch.nn.Module):
    def __init__(self, hidden_size, attention_head_size, dropout, bias=True):
        super().__init__()
        self.hidden_size = hidden_size
        self.attention_head_size = attention_head_size
        
        self.query = torch.nn.Linear(hidden_size, attention_head_size, bias=bias)
        self.key = torch.nn.Linear(hidden_size, attention_head_size, bias=bias)
        self.value = torch.nn.Linear(hidden_size, attention_head_size, bias=bias)

        self.dropout = torch.nn.Dropout(dropout)
        
    def forward(self, x): # (batch_size, sequence_length, hidden_size) -> (batch_size, sequence_length, attention_head_size)
        query = self.query(x)
        key = self.key(x)
        value = self.value(x)
        
        # Calculate the attention scores
        # softmax(Q*K.T/sqrt(head_size))*V
        attention_scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(self.attention_head_size)
        attention_probs = self.dropout(torch.nn.functional.softmax(attention_scores, dim=-1))
        
        attention_output = torch.matmul(attention_probs, value)
        return (attention_output, attention_probs)
    
class MultiHeadAttention(torch.nn.Module):
    def __init__(self, conf):
        super().__init__()
        self.hidden_size = conf["hidden_size"]
        self.num_attention_heads = conf["num_attention_heads"]
        
        self.attention_head_size = self.hidden_size // self.num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        
        self.qkv_bias = conf["qkv_bias"]
        
        self.heads = torch.nn.ModuleList([])
        
        for _ in range(self.num_attention_heads):
            self.heads.append(AttentionHead(
                self.hidden_size,
                self.attention_head_size,
                conf["attention_probs_dropout_prob"],
                self.qkv_bias
            ))
        
        self.output_projection = torch.nn.Linear(self.all_head_size, self.hidden_size)
        self.output_dropout = torch.nn.Dropout(conf["hidden_drop_prob"])
        
    def forward(self, x, output_attentions=False):
        attention_outputs = [head(x) for head in self.heads]
        attention_output = torch.cat([output for output, _ in attention_outputs], dim=-1)
        attention_output = self.output_dropout(self.output_projection(attention_output))
        
        if not output_attentions:
            return (attention_output, None)
        else:
            attention_probs = torch.stack([attention_probs for _, attention_probs in attention_outputs], dim=1)
            return (attention_output, attention_probs)
        
class MLP(torch.nn.Module):
    def __init__(self, conf):
        super().__init__()
        self.fc1 = torch.nn.Linear(conf["hidden_size"], conf["intermediate_size"])
        self.act = torch.nn.GELU()
        self.fc2 = torch.nn.Linear(conf["intermediate_size"], conf["hidden_size"])
        self.dropout = torch.nn.Dropout(conf["hidden_drop_prob"])
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x
    
class Transformer(torch.nn.Module):
    def __init__(self, conf):
        super().__init__()
        self.attention = MultiHeadAttention(conf)
        self.mlp = MLP(conf)
        self.norm1 = torch.nn.LayerNorm(conf["hidden_size"])
        self.norm2 = torch.nn.LayerNorm(conf["hidden_size"])
        
    def forward(self, x, output_attentions=False):
        attention_output, attention_probs = self.attention(self.norm1(x), output_attentions=output_attentions)
        x = x + attention_output
        mlp_output = self.mlp(self.norm2(x))
        x = x + mlp_output
        if not output_attentions:
            return (x, None)
        else:
            return (x, attention_probs)
        
class Encoder(torch.nn.Module):
    def __init__(self, conf):
        super().__init__()
        self.blocks = torch.nn.ModuleList([Transformer(conf) for _ in range(conf["num_hidden_layers"])])
        
    def forward(self, x, output_attentions=False):
        all_attentions = []
        for block in self.blocks:
            x, attention_probs = block(x, output_attentions=output_attentions)
            if output_attentions:
                all_attentions.append(attention_probs)
        if not output_attentions:
            return (x, None)
        else:
            return (x, all_attentions)
        
class ViTForClassification(torch.nn.Module):
    def __init__(self, conf):
        super().__init__()
        self.config = conf
        self.image_size = conf["img_size"]
        self.hidden_size = conf["hidden_size"]
        self.num_classes = conf["num_classes"]
        
        self.embedding = Embedding(conf)
        self.encoder = Encoder(conf)
        self.classifier = torch.nn.Linear(self.hidden_size, self.num_classes)
        
        self.apply(self._init_weights)
        
    def forward(self, x, output_attentions=False):
        embedding_output = self.embedding(x)
        encoder_output, all_attentions = self.encoder(embedding_output, output_attentions=output_attentions)
        logits = self.classifier(encoder_output[:, 0])
        if not output_attentions:
            return (logits, None)
        else:
            return (logits, all_attentions)
        
    def _init_weights(self, module):
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config["initializer_range"])
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, torch.nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        elif isinstance(module, Embedding):
            module.pos_embed.data = torch.nn.init.trunc_normal_(
                module.pos_embed.data.to(torch.float32),
                mean=0.0,
                std=self.config["initializer_range"],
            ).to(module.pos_embed.dtype)

            module.cls_token.data = torch.nn.init.trunc_normal_(
                module.cls_token.data.to(torch.float32),
                mean=0.0,
                std=self.config["initializer_range"],
            ).to(module.cls_token.dtype)