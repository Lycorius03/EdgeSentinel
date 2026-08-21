# candidate_filter — Red ball candidate selection pipeline (CV-only, NN 已移除)
# 新架构：候选来自预测 ROI 内的 CV blob，多特征（位置/颜色/面积/圆度/运动）评分关联。
# 保留：color_score.py(B 颜色比例)、shape_score.py(C 圆度/宽高比)、cv_fallback.py(纯 CV 候选源)。
# 已归档：prefilter.py(Stage A 消费 NN 检测框，见 archive/candidate_filter/prefilter.py)。
from candidate_filter.cv_fallback import generate_cv_candidates

__all__ = ["generate_cv_candidates"]
