import os
import torch
import logging
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

from model import AIMP, EnhancedMLP

# 配置日志
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# 设备配置
device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Running on: {device.upper()}")


def _configured_path(env_name: str, default: str) -> Path:
    configured = Path(os.getenv(env_name, default))
    if not configured.is_absolute():
        configured = PROJECT_ROOT / configured
    return configured


ADAPTER_DIR = _configured_path(
    "ESM_PEFT_ADAPTER_DIR",
    "models/finetuned_esm2_ia3_150M",
)
AIMP_CHECKPOINT = _configured_path(
    "ESM_PEFT_AIMP_CHECKPOINT",
    "models/net_best_aimp_model_ia3.pth",
)
CLASSIFIER_CHECKPOINT = _configured_path(
    "ESM_PEFT_CLASSIFIER_CHECKPOINT",
    "models/stable_ia3_model.pth",
)


class Predictor:
    """适配EnhancedMLP的预测器"""

    def __init__(self):
        self.feature_extractor = None
        self.classifier = None
        self._load_components()

    def _load_components(self):
        """加载模型组件"""
        try:
            # 加载特征提取器
            self._load_feature_extractor()

            # 加载增强分类器
            self._load_classifier()

            logger.info("Components loaded successfully")

        except Exception as e:
            logger.error(f"组件加载失败: {str(e)}")
            raise

    def _load_feature_extractor(self):
        """加载AIMP特征提取器"""
        self._require_path(ADAPTER_DIR, "IA3 adapter")
        self._require_path(AIMP_CHECKPOINT, "AIMP checkpoint")

        self.feature_extractor = AIMP(
            pre_feas_dim=640,
            hidden=640,
            n_transformer=1,
            dropout=0.5,
            esm_model_dir=str(ADAPTER_DIR),
            device=device
        ).eval().to(device)

        # 加载AIMP参数（跳过分类器）
        aimp_state = torch.load(
            AIMP_CHECKPOINT,
            map_location=device,
            weights_only=False
        )
        self.feature_extractor.load_state_dict(aimp_state, strict=False)

    def _load_classifier(self):
        """加载增强版分类器"""
        self._require_path(CLASSIFIER_CHECKPOINT, "classifier checkpoint")

        classifier_state = torch.load(
            CLASSIFIER_CHECKPOINT,
            map_location=device,
            weights_only=False
        )

        # 从配置构建模型
        self.classifier = EnhancedMLP(
            input_dim=640,
            hidden_dims=classifier_state["config"]["hidden_dims"]
        ).to(device)

        self.classifier.load_state_dict(classifier_state["state_dict"])
        self.classifier.eval()

    @staticmethod
    def _require_path(path: Path, label: str) -> None:
        if not path.exists():
            raise FileNotFoundError(
                f"{label} not found at {path}. "
                "See models/README.md for the expected checkpoint layout."
            )

    @torch.no_grad()
    def predict(self, sequences: list) -> tuple:
        """
        预测流程：
        1. 特征提取 → 2. 分类预测
        """
        if not sequences:
            return [], []

        # 特征提取
        features = self.feature_extractor.extract_features(sequences).to(device)

        # 分类预测
        logits = self.classifier(features)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

        # 动态阈值（与训练时一致）
        preds = (probs > 0.5).astype(int)  # 可替换为最优阈值

        return preds.tolist(), probs.tolist()


if __name__ == "__main__":
    """测试用例"""
    predictor = Predictor()

    # 测试案例
    test_seqs = [
        "SVLGKSVAKHLPHVVPVIAEKTG",  # 阳性样本
        "AAAAAA",  # 阴性样本
        "XJKL*&123",  # 非法字符
        "L" * 100  # 超长序列
    ]

    try:
        preds, probs = predictor.predict(test_seqs)
        print("\n测试结果:")
        for seq, pred, prob in zip(test_seqs, preds, probs):
            status = "抗菌肽" if pred else "非抗菌肽"
            print(f"{seq[:15]:<15} → {status} (置信度: {prob:.2%})")
    except Exception as e:
        print(f"预测失败: {str(e)}")
