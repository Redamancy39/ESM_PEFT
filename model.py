import os
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import math
import torch
from torch import nn
from transformers import AutoTokenizer, AutoModel
import warnings
from peft import PeftModel, PeftConfig

warnings.filterwarnings("ignore")
device = "cuda" if torch.cuda.is_available() else "cpu"
PROJECT_ROOT = Path(__file__).resolve().parent

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.register_buffer('encoding', self._get_timing_signal(max_len, d_model))

    def forward(self, x):
        return x + self.encoding[:, :x.size(1)]

    def _get_timing_signal(self, length, channels):
        position = torch.arange(length).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, channels, 2) * -(math.log(10000.0) / channels))
        pe = torch.zeros(length, channels)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        return pe


class TransformerModel(nn.Module):
    def __init__(self, d_model, nhead, num_layers, dim_feedforward, max_len=5000):
        super(TransformerModel, self).__init__()
        self.pos_encoder = PositionalEncoding(d_model, max_len=max_len)
        self.transformer = nn.Transformer(d_model=d_model, nhead=nhead, num_encoder_layers=num_layers,
                                          num_decoder_layers=num_layers, dim_feedforward=dim_feedforward)

    def forward(self, src, tgt):
        src = src + self.pos_encoder(src)
        output = self.transformer(src, tgt)
        return output


class HuggingfaceESM(nn.Module):
    def __init__(self, adapter_dir="models/final_adapter", device=None):
        super().__init__()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        peft_config = PeftConfig.from_pretrained(adapter_dir)
        base_model_name = os.getenv(
            "ESM_BASE_MODEL",
            peft_config.base_model_name_or_path,
        )
        local_base_model = PROJECT_ROOT / base_model_name
        if not Path(base_model_name).is_absolute() and local_base_model.exists():
            base_model_name = str(local_base_model)
        elif base_model_name == "esm2_t30_150M_UR50D":
            base_model_name = "facebook/esm2_t30_150M_UR50D"

        base_model = AutoModel.from_pretrained(
            base_model_name,
            trust_remote_code=True,
        )
        self.model = PeftModel.from_pretrained(
            base_model,
            adapter_dir,
        ).to(self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        self.repr_layer = 30

    def forward(self, prot_seqs):
        inputs = self.tokenizer(prot_seqs, return_tensors='pt', padding=True, truncation=True, max_length=50)
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)

        with torch.no_grad():
            outputs = self.model.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
            rep = outputs.hidden_states[self.repr_layer]
            rep = rep[:, 1:-1]  # 去掉 CLS/SEP
        return rep


class AIMP(torch.nn.Module):
    def __init__(self, pre_feas_dim, hidden, n_transformer, dropout, esm_model_dir, device=None):
        super(AIMP, self).__init__()

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.esm = HuggingfaceESM(adapter_dir=esm_model_dir, device=self.device)

        self.pre_embedding = nn.Sequential(
            nn.Conv1d(pre_feas_dim, hidden, kernel_size=1),
            nn.BatchNorm1d(hidden),
            nn.ELU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=1),
        )

        self.bn = nn.BatchNorm1d(pre_feas_dim)

        self.n_transformer = n_transformer

        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=hidden, nhead=4, dim_feedforward=2048),
            num_layers=self.n_transformer)

        self.transformer_act = nn.Sequential(
            nn.BatchNorm1d(hidden),
            nn.ELU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=1),
        )
        self.transformer_res = nn.Sequential(
            nn.Conv1d(hidden + hidden, hidden, kernel_size=1),
            nn.BatchNorm1d(hidden),
            nn.ELU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=1),
        )
        self.transformer_pool = nn.AdaptiveAvgPool2d((1, None))
        self.clf = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ELU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )

        self.reset_parameters()


    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, protein_sequence):
        bert_output = self.esm(protein_sequence)  # shape: [B, L, D]
        pre_feas = self.bn(bert_output.permute(0, 2, 1)).permute(0, 2, 1)
        pre_feas = self.pre_embedding(pre_feas.permute(0, 2, 1)).permute(0, 2, 1)

        transformer_out = self.transformer(pre_feas)
        transformer_out = self.transformer_act(transformer_out.permute(0, 2, 1)).permute(0, 2, 1)
        transformer_out = self.transformer_res(torch.cat([transformer_out, pre_feas], dim=-1).permute(0, 2, 1)).permute(0, 2, 1)
        transformer_out = self.transformer_pool(transformer_out).squeeze(1)

        out = self.clf(transformer_out)
        # out = torch.nn.functional.softmax(out, -1)
        return out, bert_output, pre_feas, transformer_out

    def extract_features(self, protein_list):
        """
        输入：
            protein_list: List[str]，一组蛋白质序列
        输出：
            final_feature: Tensor，[B, 128]，融合后的特征向量
        """
        with torch.no_grad():
            _, _, _, final_feature = self.forward(protein_list)
        return final_feature


# 在原有代码基础上添加以下类定义
class FeatureAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.attention(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, out_dim * 2),
            nn.BatchNorm1d(out_dim * 2),
            nn.GELU(),
            nn.Dropout(0.25),  # 保持与训练配置一致
            nn.Linear(out_dim * 2, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
            nn.Dropout(0.125)
        )
        self.shortcut = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim)
        ) if in_dim != out_dim else nn.Identity()

    def forward(self, x):
        return 0.7 * self.fc(x) + 0.3 * self.shortcut(x)


class EnhancedMLP(nn.Module):
    def __init__(self, input_dim=640, hidden_dims=[2048, 1024]):
        super().__init__()
        self.attention = FeatureAttention(input_dim)
        layers = []
        for hidden_dim in hidden_dims:
            layers.append(ResidualBlock(input_dim, hidden_dim))
            input_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.classifier = nn.Linear(input_dim, 2)

        # 初始化权重
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.attention(x)
        return self.classifier(self.backbone(x))
