# 模块名: decision.filter_fusion 功能: Layer 4 of the five-layer filter pipeline - DL/CV agreement check 所属系统: EdgeSentinel 创建日期: 2026-07-21 最后修改: 2026-07-21 Compares the deep-learning detector confidence with the computer-vision mask ratio; high agreement indicates both modalities see the same object.

from typing import Any, Dict


class FusionFilter:
    # Layer 4 filter: checks DL/CV modality agreement; the agreement metric is 1 - |detector_confidence - cv_mask_ratio|, a value near 1.0 means both streams agree strongly, near 0.0 means they contradict each other.

    __slots__ = ()

    @staticmethod
    def evaluate(
        detector_confidence: float,
        cv_mask_ratio: float,
    ) -> Dict[str, Any]:
        # Compute DL/CV agreement and decide pass/fail; detector_confidence: confidence from the DL detector (ST-YOLOXn), float in [0,1]; cv_mask_ratio: ratio of red pixels in the CV mask region, float in [0,1]; returns dict with passed (bool, True if agreement >= 0.3) and cv_dl_agreement (float, agreement score in [0,1]). How closely the two pipelines agree
        agreement = 1.0 - abs(detector_confidence - cv_mask_ratio)

        # Require at least 30 % agreement to pass
        passed = agreement >= 0.3

        return {
            "passed": passed,
            "cv_dl_agreement": agreement,
        }
