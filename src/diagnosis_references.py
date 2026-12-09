"""Curated technical references for explaining bearing diagnosis results."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DiagnosisReference:
    id: str
    title: str
    url: str
    summary: str
    terms: tuple[str, ...]


REFERENCES = (
    DiagnosisReference(
        id="shap-waterfall",
        title="SHAP 官方文档 · 单次预测的特征贡献",
        url="https://shap.readthedocs.io/en/stable/generated/shap.plots.waterfall.html",
        summary="SHAP 用于解释各特征怎样使被解释模型的输出偏离背景数据的期望值。贡献方向对应模型输出，不提供现场故障的因果证明。",
        terms=(
            "shap", "证据", "依据", "特征贡献", "模型解释", "为什么是非", "为什么不是",
            "为什么判", "为什么会判", "为什么这样判", "为什么得到这个", "怎么判定",
        ),
    ),
    DiagnosisReference(
        id="fag-lubrication-monitoring",
        title="FAG《滚动轴承润滑》§5.3",
        url=(
            "https://www.schaeffler.com/remotemedien/media/_shared_media/08_media_library/"
            "01_publications/schaeffler_2/publication/downloads_18/wl_81115_4_de_en.pdf"
        ),
        summary="排查润滑相关问题时，可把振动或温度变化与润滑剂状态及供给系统一起核查。现场可参考油位、油压、流量和油温等与设备润滑方式相符的指标。",
        terms=("润滑", "缺油", "供油", "温度", "磨损", "复核", "维护", "核查", "现场"),
    ),
    DiagnosisReference(
        id="skf-condition-monitoring",
        title="SKF Evolution《并行状态监测》",
        url="https://evolution.skf.com/us/parallel-condition-monitoring-3/",
        summary="将振动测量与设备参考值对比可帮助发现状态变化。包络法能帮助发现部分高频故障信号，但该资料讨论的是通用监测手段，未给出本模型特征的判定阈值。",
        terms=("频谱", "振动", "包络", "高频", "冲击", "基线", "工况", "趋势", "roi"),
    ),
    DiagnosisReference(
        id="skf-grease-mechanisms",
        title="SKF Evolution《滚动轴承中的润滑脂润滑机理》",
        url="https://evolution.skf.com/us/grease-lubrication-mechanisms-in-rolling-bearing-systems/",
        summary="滚动接触区域的油膜依赖润滑剂补给。补给不足可能使油膜变薄，脂的流动性和温度会影响这些过程。",
        terms=("油膜", "润滑脂", "补脂", "供脂", "滚动接触", "润滑机理"),
    ),
)


def match_references(question: str) -> list[DiagnosisReference]:
    """Return up to two relevant excerpts using only the question text."""
    text = question.casefold()
    ranked = [
        (sum(term in text for term in reference.terms), reference)
        for reference in REFERENCES
    ]
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [reference for score, reference in ranked[:2] if score > 0]


def append_reference_links(answer: str, question: str, reference_ids: list[str]) -> str:
    """Append links only for sources selected from this question's candidates."""
    if not reference_ids:
        return answer
    links = [
        f"[{reference.title}]({reference.url})"
        for reference in match_references(question)
        if reference.id in reference_ids
    ]
    return f"{answer}\n\n参考资料：{' · '.join(links)}" if links else answer
