"""HTML 报告生成 — 三层决策可视化 + 绩效归因。

生成单文件 HTML，包含：
  1. 核心绩效指标汇总卡片
  2. 净值曲线（策略 vs 基准）
  3. 超额收益时序
  4. 月度收益热力图
  5. L1 风格强势分布（各期强势风格占比）
  6. L2 行业出现频率（哪些行业被最频繁选中）
  7. L3 个股持仓换手可视化
  8. 最大回撤区间标注
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>自上而下量化策略回测报告</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5.4.3/dist/echarts.min.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; background: #f5f7fa; color: #333; }}
  .header {{ background: linear-gradient(135deg, #1a237e, #283593); color: white; padding: 28px 40px; }}
  .header h1 {{ font-size: 24px; font-weight: 600; }}
  .header p {{ font-size: 13px; opacity: 0.75; margin-top: 6px; }}
  .container {{ max-width: 1400px; margin: 0 auto; padding: 24px 20px; }}
  .metrics-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 12px; margin-bottom: 24px; }}
  .metric-card {{ background: white; border-radius: 10px; padding: 18px 20px; box-shadow: 0 1px 4px rgba(0,0,0,.08); }}
  .metric-card .label {{ font-size: 12px; color: #888; margin-bottom: 6px; }}
  .metric-card .value {{ font-size: 22px; font-weight: 700; }}
  .value.positive {{ color: #e53935; }}
  .value.negative {{ color: #43a047; }}
  .value.neutral   {{ color: #1565c0; }}
  .chart-card {{ background: white; border-radius: 10px; padding: 20px; box-shadow: 0 1px 4px rgba(0,0,0,.08); margin-bottom: 20px; }}
  .chart-card h2 {{ font-size: 15px; font-weight: 600; color: #555; margin-bottom: 14px; }}
  .chart {{ height: 340px; }}
  .chart-lg {{ height: 420px; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
  .three-col {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 20px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{ background: #f0f2f5; padding: 9px 12px; text-align: left; color: #555; }}
  td {{ padding: 8px 12px; border-bottom: 1px solid #f0f2f5; }}
  tr:hover td {{ background: #fafbfc; }}
  @media (max-width: 900px) {{ .two-col, .three-col {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<div class="header">
  <h1>&#x1F4CA; 自上而下量化策略回测报告</h1>
  <p>回测区间：{start_date} ～ {end_date} | 策略：{strategy_name}</p>
</div>
<div class="container">

<!-- 绩效指标卡片 -->
<div class="metrics-grid">
  {metric_cards_html}
</div>

<!-- 净值曲线 -->
<div class="chart-card">
  <h2>净值曲线（策略 vs 基准）</h2>
  <div id="navChart" class="chart-lg"></div>
</div>

<!-- 超额收益 -->
<div class="chart-card">
  <h2>超额收益（累计）</h2>
  <div id="excessChart" class="chart"></div>
</div>

<!-- 月度收益热力图 + 回撤 -->
<div class="two-col">
  <div class="chart-card">
    <h2>月度收益热力图</h2>
    <div id="monthlyChart" class="chart"></div>
  </div>
  <div class="chart-card">
    <h2>历史回撤</h2>
    <div id="ddChart" class="chart"></div>
  </div>
</div>

<!-- 三层决策可视化 -->
<div class="three-col">
  <div class="chart-card">
    <h2>L1 强势风格分布</h2>
    <div id="styleChart" class="chart"></div>
  </div>
  <div class="chart-card">
    <h2>L2 精选行业频率 Top-15</h2>
    <div id="industryChart" class="chart"></div>
  </div>
  <div class="chart-card">
    <h2>L3 持仓数量时序</h2>
    <div id="holdingsChart" class="chart"></div>
  </div>
</div>

</div>

<script>
var navData = {nav_data};
var styleData = {style_data};
var industryData = {industry_data};
var holdingsData = {holdings_data};
var monthlyData = {monthly_data};
var ddData = {dd_data};

function initNavChart() {{
  var chart = echarts.init(document.getElementById("navChart"));
  chart.setOption({{
    tooltip: {{ trigger: "axis", formatter: function(p) {{
      return p[0].axisValue + "<br/>" +
        p.map(x => x.seriesName + ": " + x.value[1].toFixed(4)).join("<br/>");
    }} }},
    legend: {{ data: ["策略净值", "基准净值"] }},
    xAxis: {{ type: "time" }},
    yAxis: {{ type: "value", name: "净值", scale: true }},
    series: [
      {{ name: "策略净值", type: "line", data: navData.strategy, lineStyle: {{ width: 2 }}, smooth: false }},
      {{ name: "基准净值", type: "line", data: navData.benchmark, lineStyle: {{ width: 1.5, type: "dashed" }}, smooth: false }}
    ]
  }});
}}

function initExcessChart() {{
  var chart = echarts.init(document.getElementById("excessChart"));
  chart.setOption({{
    tooltip: {{ trigger: "axis" }},
    xAxis: {{ type: "time" }},
    yAxis: {{ type: "value", name: "超额净值", scale: true }},
    series: [{{
      name: "超额净值",
      type: "line",
      data: navData.excess,
      lineStyle: {{ width: 2, color: "#e53935" }},
      areaStyle: {{ opacity: 0.08, color: "#e53935" }}
    }}]
  }});
}}

function initMonthlyChart() {{
  var chart = echarts.init(document.getElementById("monthlyChart"));
  var months = ["1月","2月","3月","4月","5月","6月","7月","8月","9月","10月","11月","12月"];
  chart.setOption({{
    tooltip: {{ position: "top", formatter: function(p) {{
      return p.name + "<br/>" + (p.value[2] * 100).toFixed(2) + "%";
    }} }},
    grid: {{ top: "5%", left: "80px" }},
    xAxis: {{ type: "category", data: months }},
    yAxis: {{ type: "category", data: monthlyData.years }},
    visualMap: {{ min: -0.15, max: 0.15, calculable: true,
      orient: "horizontal", left: "center", bottom: "0%",
      inRange: {{ color: ["#43a047", "#fff", "#e53935"] }} }},
    series: [{{ type: "heatmap", data: monthlyData.values,
      label: {{ show: true, formatter: function(p) {{ return (p.value[2]*100).toFixed(1)+"%"; }} }} }}]
  }});
}}

function initDDChart() {{
  var chart = echarts.init(document.getElementById("ddChart"));
  chart.setOption({{
    tooltip: {{ trigger: "axis", formatter: function(p) {{
      return p[0].axisValue + "<br/>回撤: " + (p[0].value[1]*100).toFixed(2) + "%";
    }} }},
    xAxis: {{ type: "time" }},
    yAxis: {{ type: "value", name: "回撤", inverse: false }},
    series: [{{
      name: "最大回撤",
      type: "line",
      data: ddData,
      lineStyle: {{ width: 1.5, color: "#e53935" }},
      areaStyle: {{ opacity: 0.15, color: "#e53935" }}
    }}]
  }});
}}

function initStyleChart() {{
  var chart = echarts.init(document.getElementById("styleChart"));
  chart.setOption({{
    tooltip: {{ trigger: "item" }},
    series: [{{
      type: "pie", radius: ["35%", "60%"],
      data: styleData,
      label: {{ formatter: "{{b}}: {{c}}" }}
    }}]
  }});
}}

function initIndustryChart() {{
  var chart = echarts.init(document.getElementById("industryChart"));
  chart.setOption({{
    tooltip: {{ trigger: "axis" }},
    xAxis: {{ type: "value" }},
    yAxis: {{ type: "category", data: industryData.names, axisLabel: {{ fontSize: 11 }} }},
    series: [{{ name: "出现次数", type: "bar", data: industryData.counts, itemStyle: {{ color: "#1565c0" }} }}]
  }});
}}

function initHoldingsChart() {{
  var chart = echarts.init(document.getElementById("holdingsChart"));
  chart.setOption({{
    tooltip: {{ trigger: "axis" }},
    xAxis: {{ type: "time" }},
    yAxis: {{ type: "value", name: "持仓数量" }},
    series: [{{ name: "持仓数量", type: "line", data: holdingsData, step: "start" }}]
  }});
}}

initNavChart();
initExcessChart();
initMonthlyChart();
initDDChart();
initStyleChart();
initIndustryChart();
initHoldingsChart();

window.addEventListener("resize", function() {{
  ["navChart","excessChart","monthlyChart","ddChart","styleChart","industryChart","holdingsChart"]
    .forEach(id => echarts.getInstanceByDom(document.getElementById(id))?.resize());
}});
</script>
</body>
</html>
"""


def generate_report(
    result,
    decision_log: list[dict[str, Any]],
    out_path: str | Path = "data/cache/report.html",
) -> Path:
    """生成 HTML 回测报告。

    Parameters
    ----------
    result : BacktestResult
    decision_log : list[dict]
        TopDownStrategy.decision_log 返回的决策记录列表。
    out_path : str | Path
        输出 HTML 文件路径。
    """
    from engine.metrics import calc_metrics

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    nav = result.nav
    report = calc_metrics(nav)
    strategy_name = result.strategy_name

    # 日期范围
    start_date = str(nav.index.min().date()) if hasattr(nav.index.min(), "date") else str(nav.index.min())
    end_date = str(nav.index.max().date()) if hasattr(nav.index.max(), "date") else str(nav.index.max())

    # ── 指标卡片 ───────────────────────────────────────────────────────────────
    excess = report.annual_return - report.benchmark_annual_return
    metric_items = [
        ("年化超额收益", f"{excess:+.2%}", "positive" if excess > 0 else "negative"),
        ("年化收益率", f"{report.annual_return:.2%}", "positive" if report.annual_return > 0 else "negative"),
        ("基准年化收益", f"{report.benchmark_annual_return:.2%}", "neutral"),
        ("夏普比率", f"{report.sharpe_ratio:.3f}", "positive" if report.sharpe_ratio > 1 else "neutral"),
        ("信息比率(IR)", f"{report.information_ratio:.3f}", "positive" if report.information_ratio > 0.5 else "neutral"),
        ("最大回撤", f"{report.max_drawdown:.2%}", "negative"),
        ("Calmar 比率", f"{report.calmar_ratio:.3f}", "neutral"),
        ("月度胜率", f"{report.win_rate:.2%}", "neutral"),
    ]
    cards_html = "\n  ".join(
        f'<div class="metric-card"><div class="label">{label}</div>'
        f'<div class="value {cls}">{val}</div></div>'
        for label, val, cls in metric_items
    )

    # ── 净值曲线数据 ───────────────────────────────────────────────────────────
    def _nav_series(ret_col: str, label: str) -> list:
        s = (1 + nav[ret_col]).cumprod()
        return [[str(idx.date()), float(round(v, 6))] for idx, v in s.items()]

    strategy_nav = _nav_series("strategy_ret", "策略")
    benchmark_nav = _nav_series("benchmark_ret", "基准")

    # 超额
    strat_s = (1 + nav["strategy_ret"]).cumprod()
    bm_s = (1 + nav["benchmark_ret"]).cumprod()
    excess_s = (strat_s / bm_s)
    excess_series = [[str(idx.date()), float(round(v, 6))] for idx, v in excess_s.items()]

    nav_data = {
        "strategy": strategy_nav,
        "benchmark": benchmark_nav,
        "excess": excess_series,
    }

    # ── 回撤 ──────────────────────────────────────────────────────────────────
    nav_cum = strat_s
    rolling_max = nav_cum.cummax()
    drawdown = (nav_cum / rolling_max - 1)
    dd_data = [[str(idx.date()), float(round(v, 6))] for idx, v in drawdown.items()]

    # ── 月度热力图 ─────────────────────────────────────────────────────────────
    monthly_ret = nav["strategy_ret"].resample("ME").apply(lambda x: (1 + x).prod() - 1)
    monthly_values = []
    years_set: list[str] = []
    for ts, v in monthly_ret.items():
        y, m = str(ts.year), ts.month - 1
        if str(ts.year) not in years_set:
            years_set.append(str(ts.year))
        monthly_values.append([m, years_set.index(str(ts.year)), float(round(v, 6))])
    monthly_data = {"years": years_set, "values": monthly_values}

    # ── 三层决策 ──────────────────────────────────────────────────────────────
    style_counter: dict[str, int] = {}
    industry_counter: dict[str, int] = {}
    holdings_series: list[list] = []

    for rec in decision_log:
        dt_str = str(rec["date"])
        try:
            dt = pd.Timestamp(dt_str)
        except Exception:
            dt = pd.Timestamp.now()

        for s in rec.get("active_styles", []):
            style_counter[s] = style_counter.get(s, 0) + 1
        for ind in rec.get("selected_industries", []):
            industry_counter[ind] = industry_counter.get(ind, 0) + 1
        holdings_series.append([str(dt.date()), rec.get("n_stocks", 0)])

    style_data = [{"name": k, "value": v} for k, v in sorted(style_counter.items(), key=lambda x: -x[1])]

    top_industries = sorted(industry_counter.items(), key=lambda x: -x[1])[:15]
    industry_data = {
        "names": [x[0] for x in reversed(top_industries)],
        "counts": [x[1] for x in reversed(top_industries)],
    }

    # ── 渲染 HTML ─────────────────────────────────────────────────────────────
    html = _HTML_TEMPLATE.format(
        start_date=start_date,
        end_date=end_date,
        strategy_name=strategy_name,
        metric_cards_html=cards_html,
        nav_data=json.dumps(nav_data, ensure_ascii=False),
        style_data=json.dumps(style_data, ensure_ascii=False),
        industry_data=json.dumps(industry_data, ensure_ascii=False),
        holdings_data=json.dumps(holdings_series, ensure_ascii=False),
        monthly_data=json.dumps(monthly_data, ensure_ascii=False),
        dd_data=json.dumps(dd_data, ensure_ascii=False),
    )

    out_path.write_text(html, encoding="utf-8")
    logger.info("HTML 报告已写入: %s", out_path)
    return out_path
